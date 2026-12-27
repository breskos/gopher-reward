package pg

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
)

// State-dependent exploration (gSDE, Raffin et al. 2022) for a Gaussian policy.
//
// The actor gives only the mean μ(s). The noise of an action is εᵀz(s): z(s) are
// the activations of the actor's last hidden layer and ε is a matrix with one
// row per feature and one column per action dimension, drawn from N(0, σ²)
// elementwise and kept for several steps. The noise is therefore a smooth
// function of the state while ε is kept, instead of independent at every step.
//
// For a fixed state the action is Gaussian with mean μ_j(s) and variance
// v_j(s) = Σ_i z_i(s)² σ_ij², independent across j. The log standard
// deviations log σ_ij are parameters of their own, learned by Adam with the
// policy loss; the features are treated as constants in their gradient (no
// gradient flows from the variance into the network), as in the reference
// implementation.

// sdeVarianceFloor keeps v_j away from zero when every feature is zero.
const sdeVarianceFloor = 1e-8

// sdeState holds the parameters, their optimizer and the current noise.
type sdeState struct {
	feat, dim int
	logSigma  []float64 // feat×dim, row-major: entry i*dim+j
	m, v      []float64 // Adam moments of logSigma
	t         int       // Adam steps
	noise     []float64 // the drawn ε, feat×dim
}

func newSDE(feat, dim int, init float64) *sdeState {
	n := feat * dim
	s := &sdeState{feat: feat, dim: dim, logSigma: make([]float64, n), m: make([]float64, n), v: make([]float64, n), noise: make([]float64, n)}
	for i := range s.logSigma {
		s.logSigma[i] = init
	}
	return s
}

// resample draws a new noise matrix from rng.
func (s *sdeState) resample(rng *rand.Rand) {
	for i := range s.noise {
		s.noise[i] = math.Exp(clampLogStd(s.logSigma[i])) * rng.NormFloat64()
	}
}

// sdeBody returns a network made of all but the last layer of actor: its
// output is the features z. The layers are shared, so the body follows the
// actor's updates.
func sdeBody(actor *nn.Network) *nn.Network {
	return &nn.Network{Layers: actor.Layers[:len(actor.Layers)-1]}
}

// sample returns μ + εᵀz for the mean y and the features z.
func (s *sdeState) sample(y, z []float64) []float64 {
	out := make([]float64, s.dim)
	for j := range s.dim {
		a := y[j]
		for i, zi := range z {
			a += zi * s.noise[i*s.dim+j]
		}
		out[j] = a
	}
	return out
}

// variances writes v_j(z) into out.
func (s *sdeState) variances(z, out []float64) {
	for j := range s.dim {
		v := sdeVarianceFloor
		for i, zi := range z {
			sig := math.Exp(clampLogStd(s.logSigma[i*s.dim+j]))
			v += zi * zi * sig * sig
		}
		out[j] = v
	}
}

// logp returns the log-density of a under mean y and the variances of z.
func (s *sdeState) logp(y, a, z []float64) float64 {
	v := make([]float64, s.dim)
	s.variances(z, v)
	lp := 0.0
	for j := range s.dim {
		d := a[j] - y[j]
		lp += -0.5*d*d/v[j] - 0.5*math.Log(v[j]) - 0.5*log2Pi
	}
	return lp
}

// entropy returns the entropy of the action distribution at features z.
func (s *sdeState) entropy(z []float64) float64 {
	v := make([]float64, s.dim)
	s.variances(z, v)
	h := 0.0
	for _, vj := range v {
		h += 0.5 * (log2Pi + 1 + math.Log(vj))
	}
	return h
}

// grad writes the gradient of the policy loss of one step into dz (the mean,
// d loss/dμ) and gs (d loss/d log σ, feat×dim), and returns the loss. c and
// active come from surrogate; beta is the entropy coefficient.
func (s *sdeState) grad(y, a, z []float64, c float64, active bool, beta float64, dz, gs []float64) {
	v := make([]float64, s.dim)
	s.variances(z, v)
	for j := range s.dim {
		d := a[j] - y[j]
		if active {
			dz[j] += -c * d / v[j]
		}
		q := d*d/v[j] - 1
		for i, zi := range z {
			k := i*s.dim + j
			ls := s.logSigma[k]
			if ls < logStdMin || ls > logStdMax {
				continue
			}
			sig := math.Exp(ls)
			r := zi * zi * sig * sig / v[j]
			g := -beta * r
			if active {
				g += -c * r * q
			}
			gs[k] += g
		}
	}
}

// step applies the mean of the gradients gs (one per sample) to logSigma with
// Adam, after clipping their mean to the norm clip when clip is positive.
func (s *sdeState) step(gs [][]float64, lr, clip float64) {
	n := len(s.logSigma)
	g := make([]float64, n)
	for _, row := range gs {
		for k, v := range row {
			g[k] += v
		}
	}
	norm := 0.0
	for k := range g {
		g[k] /= float64(len(gs))
		norm += g[k] * g[k]
	}
	norm = math.Sqrt(norm)
	if clip > 0 && norm > clip {
		for k := range g {
			g[k] *= clip / norm
		}
	}
	const b1, b2, eps = 0.9, 0.999, 1e-8
	s.t++
	c1 := 1 - math.Pow(b1, float64(s.t))
	c2 := 1 - math.Pow(b2, float64(s.t))
	for k := range g {
		s.m[k] = b1*s.m[k] + (1-b1)*g[k]
		s.v[k] = b2*s.v[k] + (1-b2)*g[k]*g[k]
		s.logSigma[k] -= lr * (s.m[k] / c1) / (math.Sqrt(s.v[k]/c2) + eps)
	}
}

// sdeFile is the stored form of the state in a checkpoint. The noise is not
// stored: it is drawn again at the start of every rollout, and checkpoints are
// taken between rollouts.
type sdeFile struct {
	Features int       `json:"features"`
	Dim      int       `json:"dim"`
	LogSigma []float64 `json:"log_sigma"`
	M        []float64 `json:"m"`
	V        []float64 `json:"v"`
	T        int       `json:"t"`
}

func (s *sdeState) file() *sdeFile {
	return &sdeFile{Features: s.feat, Dim: s.dim, LogSigma: slices.Clone(s.logSigma), M: slices.Clone(s.m), V: slices.Clone(s.v), T: s.t}
}

// restoreSDE checks the stored state against the actor and returns it.
func restoreSDE(f *sdeFile, feat, dim int) (*sdeState, error) {
	n := feat * dim
	if f.Features != feat || f.Dim != dim || len(f.LogSigma) != n || len(f.M) != n || len(f.V) != n || f.T < 0 {
		return nil, fmt.Errorf("pg: checkpoint state-dependent noise has %d features, %d dimensions and %d parameters; the actor needs %d, %d and %d", f.Features, f.Dim, len(f.LogSigma), feat, dim, n)
	}
	for _, x := range f.LogSigma {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return nil, errors.New("pg: checkpoint state-dependent noise has a value that is not finite")
		}
	}
	s := newSDE(feat, dim, 0)
	copy(s.logSigma, f.LogSigma)
	copy(s.m, f.M)
	copy(s.v, f.V)
	s.t = f.T
	return s, nil
}

// LogStd returns a copy of the learned log standard deviations, one row per
// feature of the actor's last hidden layer and one column per action dimension.
func (s *sdeState) LogStd() [][]float64 {
	out := make([][]float64, s.feat)
	for i := range out {
		out[i] = slices.Clone(s.logSigma[i*s.dim : (i+1)*s.dim])
	}
	return out
}
