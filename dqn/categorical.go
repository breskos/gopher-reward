package dqn

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

// Values maps an observation to one value per action. *nn.Network (Result.Q) and
// *Categorical (Result.Categorical) are Values, so Greedy and MaskedGreedy take
// either.
type Values interface {
	Predict(obs []float64) ([]float64, error)
}

// Categorical is the value function of a run with Config.Atoms: the categorical
// distribution of the return of every action over a fixed support of atoms
// (C51, Bellemare et al., 2017). Its Q-values are the expectations of the
// distributions, which are not linear in the network's outputs, so it is not one
// network as Result.Q is.
type Categorical struct {
	// Net maps an observation to Actions·Atoms logits, action by action: the
	// logits of action a are the outputs a·Atoms to (a+1)·Atoms − 1. The softmax
	// of an action's logits is its distribution. It is an ordinary network and can
	// be exported as one; the softmax and the expectation are applied by Predict.
	Net *nn.Network
	// Support holds the values of the atoms, evenly spaced from VMin to VMax.
	Support []float64
}

// Actions returns the number of actions, or 0 for a value function that is not
// complete (see Predict).
func (c *Categorical) Actions() int {
	if c.check() != nil {
		return 0
	}
	return c.Net.Layers[len(c.Net.Layers)-1].Outputs / len(c.Support)
}

// check reports a value function that cannot predict: no network, a support of
// fewer than two atoms, or outputs that are not a multiple of the atoms.
func (c *Categorical) check() error {
	if c == nil || c.Net == nil || len(c.Net.Layers) == 0 {
		return errors.New("dqn: categorical value function without a network")
	}
	if len(c.Support) < 2 {
		return fmt.Errorf("dqn: categorical support has %d atoms, at least 2 are needed", len(c.Support))
	}
	if out := c.Net.Layers[len(c.Net.Layers)-1].Outputs; out == 0 || out%len(c.Support) != 0 {
		return fmt.Errorf("dqn: categorical network has %d outputs, not a multiple of the %d atoms", out, len(c.Support))
	}
	return nil
}

// logits runs the network after the checks.
func (c *Categorical) logits(obs []float64) ([]float64, error) {
	if err := c.check(); err != nil {
		return nil, err
	}
	return c.Net.Predict(obs)
}

// Distribution returns for every action the probabilities of the atoms.
func (c *Categorical) Distribution(obs []float64) ([][]float64, error) {
	logits, err := c.logits(obs)
	if err != nil {
		return nil, err
	}
	k := len(c.Support)
	out := make([][]float64, len(logits)/k)
	for a := range out {
		out[a] = softmax(logits[a*k : (a+1)*k])
	}
	return out, nil
}

// Predict returns the Q-value of every action: the expectation of its
// distribution over the support.
//
// A value function without a network, with fewer than two atoms, or with a
// network whose outputs are not a multiple of the atoms returns an error.
func (c *Categorical) Predict(obs []float64) ([]float64, error) {
	logits, err := c.logits(obs)
	if err != nil {
		return nil, err
	}
	k := len(c.Support)
	q := make([]float64, len(logits)/k)
	expectations(logits, c.Support, len(q), q)
	return q, nil
}

// categoricalVersion is the version of the stored form of a Categorical.
const categoricalVersion = 1

type categoricalState struct {
	Version int       `json:"version"`
	Support []float64 `json:"support"`
	Net     []byte    `json:"network"`
}

// Write stores the value function as JSON: the support and the network.
func (c *Categorical) Write(w io.Writer) error {
	if err := c.check(); err != nil {
		return err
	}
	return json.NewEncoder(w).Encode(categoricalState{Version: categoricalVersion, Support: c.Support, Net: netBytes(c.Net)})
}

// ReadCategorical reads a value function written by Categorical.Write. It checks
// the version, the support and that the network has a multiple of the atoms as
// outputs.
func ReadCategorical(r io.Reader) (*Categorical, error) {
	var s categoricalState
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return nil, fmt.Errorf("dqn: categorical: %w", err)
	}
	if s.Version != categoricalVersion {
		return nil, fmt.Errorf("dqn: categorical version %d is not supported; this library reads version %d", s.Version, categoricalVersion)
	}
	if err := checkSupport(s.Support); err != nil {
		return nil, err
	}
	net, err := persist.ReadNetwork(bytes.NewReader(s.Net))
	if err != nil {
		return nil, fmt.Errorf("dqn: categorical network: %w", err)
	}
	if out := net.Layers[len(net.Layers)-1].Outputs; out%len(s.Support) != 0 {
		return nil, fmt.Errorf("dqn: categorical network has %d outputs, not a multiple of the %d atoms", out, len(s.Support))
	}
	return &Categorical{Net: net, Support: s.Support}, nil
}

// checkSupport checks a stored support: at least two finite atoms in increasing
// order.
func checkSupport(s []float64) error {
	if len(s) < 2 {
		return fmt.Errorf("dqn: categorical support has %d atoms; it needs at least two", len(s))
	}
	for i, v := range s {
		if math.IsNaN(v) || math.IsInf(v, 0) || (i > 0 && v <= s[i-1]) {
			return errors.New("dqn: categorical support must be finite and increasing")
		}
	}
	return nil
}

// support returns the atoms of the configuration, evenly spaced from VMin to
// VMax, or nil without Atoms.
func (c Config) support() []float64 {
	if c.Atoms < 2 {
		return nil
	}
	s := make([]float64, c.Atoms)
	d := (c.VMax - c.VMin) / float64(c.Atoms-1)
	for j := range s {
		s[j] = c.VMin + float64(j)*d
	}
	s[c.Atoms-1] = c.VMax
	return s
}

// softmax returns the softmax of x.
func softmax(x []float64) []float64 {
	p := make([]float64, len(x))
	softmaxInto(x, p)
	return p
}

// softmaxInto writes the softmax of x to p.
func softmaxInto(x, p []float64) {
	m := math.Inf(-1)
	for _, v := range x {
		m = math.Max(m, v)
	}
	var sum float64
	for i, v := range x {
		p[i] = math.Exp(v - m)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
}

// expectations writes to q the expectation over the support of the softmax of
// each action's logits.
func expectations(logits, support []float64, actions int, q []float64) {
	expectationsInto(logits, support, actions, q, make([]float64, len(support)))
}

// expectationsInto is expectations with p as the buffer of the probabilities.
func expectationsInto(logits, support []float64, actions int, q, p []float64) {
	k := len(support)
	for a := range actions {
		softmaxInto(logits[a*k:(a+1)*k], p)
		var e float64
		for j, pj := range p {
			e += pj * support[j]
		}
		q[a] = e
	}
}

// project writes to m the distribution of reward + gamma·Z projected onto the
// support, where Z has the probabilities p over the support; a nil p (a terminal
// state, with gamma zero) puts all mass on the reward. Each shifted atom is
// clipped to the support and split between its two neighbours in proportion to
// its distance to them.
func project(m, support, p []float64, reward, gamma float64) {
	clear(m)
	if p == nil {
		spread(m, support, reward, 1)
		return
	}
	for j, mass := range p {
		if mass != 0 {
			spread(m, support, reward+gamma*support[j], mass)
		}
	}
}

// spread adds mass at the value v to m, clipped to the support and split between
// the two nearest atoms in proportion to the distances.
func spread(m, support []float64, v, mass float64) {
	k := len(support)
	lo, hi := support[0], support[k-1]
	b := (math.Min(hi, math.Max(lo, v)) - lo) / ((hi - lo) / float64(k-1))
	l := min(max(int(math.Floor(b)), 0), k-1)
	u := min(max(int(math.Ceil(b)), 0), k-1)
	if l == u {
		m[l] += mass
		return
	}
	m[l] += mass * (float64(u) - b)
	m[u] += mass * (b - float64(l))
}

// categoricalGradient returns, for the logits of the action taken, the gradient
// of the cross-entropy −Σ m_j log p_j with respect to them, w·(p − m), and the
// Kullback-Leibler divergence of the prediction p from the target m, which sets
// the priority (as in the Rainbow paper).
func categoricalGradient(logits, m []float64, w float64, dz []float64) float64 {
	return categoricalGradientInto(logits, m, w, dz, make([]float64, len(logits)))
}

// categoricalGradientInto is categoricalGradient with p as the buffer of the
// probabilities.
func categoricalGradientInto(logits, m []float64, w float64, dz, p []float64) float64 {
	softmaxInto(logits, p)
	var kl float64
	for j, pj := range p {
		dz[j] = w * (pj - m[j])
		if m[j] > 0 {
			kl += m[j] * (math.Log(m[j]) - math.Log(math.Max(pj, 1e-300)))
		}
	}
	return kl
}
