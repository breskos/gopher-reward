package dqn

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/transition"
)

// quantileKappa is the threshold of the Huber part of the quantile loss.
const quantileKappa = 1.0

// netShape describes how the raw outputs of the head become the values z[a*K+j]
// of every action a and quantile (or atom) j, and from them the Q-values. Without
// Dueling the raw outputs are the values. With Dueling the raw outputs are the N·K
// advantages followed by K state values: z[a,j] = V[j] + A[a,j] − mean over
// actions of A[·,j]. With a support (the categorical distribution) z holds the
// logits of the atoms: the probabilities of action a are the softmax of its K
// logits, and its Q-value is their expectation over the support.
type netShape struct {
	actions   int // N
	quantiles int // K, at least one: the quantiles, or the atoms of the support
	dueling   bool
	z         int       // N·K
	raw       int       // number of raw outputs: N·K, plus K with Dueling
	support   []float64 // the atom values of the categorical distribution; nil otherwise
}

func newShape(actions, quantiles int, dueling bool, support []float64) netShape {
	k := max(1, quantiles)
	s := netShape{actions: actions, quantiles: k, dueling: dueling, z: actions * k, raw: actions * k, support: support}
	if dueling {
		s.raw += k
	}
	return s
}

// toZ maps the raw outputs to the quantile values.
func (s netShape) toZ(raw, z []float64) {
	if !s.dueling {
		copy(z, raw[:s.z])
		return
	}
	n, k := s.actions, s.quantiles
	for j := range k {
		var mean float64
		for b := range n {
			mean += raw[b*k+j]
		}
		mean /= float64(n)
		v := raw[s.z+j]
		for a := range n {
			z[a*k+j] = v + raw[a*k+j] - mean
		}
	}
}

// toRaw maps a gradient with respect to the quantile values to the gradient with
// respect to the raw outputs (the transpose of toZ).
func (s netShape) toRaw(dz, raw []float64) {
	if !s.dueling {
		copy(raw, dz[:s.z])
		return
	}
	n, k := s.actions, s.quantiles
	for j := range k {
		var sum float64
		for a := range n {
			sum += dz[a*k+j]
		}
		raw[s.z+j] = sum
		for b := range n {
			raw[b*k+j] = dz[b*k+j] - sum/float64(n)
		}
	}
}

// qFromZ returns the value of every action: the mean over its quantiles, or the
// expectation of its categorical distribution.
func (s netShape) qFromZ(z, q []float64) {
	k := s.quantiles
	if s.support != nil {
		expectations(z, s.support, s.actions, q)
		return
	}
	for a := range s.actions {
		var sum float64
		for j := range k {
			sum += z[a*k+j]
		}
		q[a] = sum / float64(k)
	}
}

// best returns the allowed action with the highest value for the quantile values
// z; a nil mask allows every action.
func (s netShape) best(z []float64, m []bool) int {
	q := make([]float64, s.actions)
	s.qFromZ(z, q)
	mask.Apply(q, m)
	return argmax(q)
}

// zMatrix returns the matrix (N·K × raw) that maps the raw outputs to z. It is
// linear, so a head with it is one linear layer.
func (s netShape) zMatrix() [][]float64 {
	m := make([][]float64, s.z)
	for i := range m {
		m[i] = make([]float64, s.raw)
	}
	e := make([]float64, s.raw)
	z := make([]float64, s.z)
	for r := range s.raw {
		clear(e)
		e[r] = 1
		s.toZ(e, z)
		for i := range s.z {
			m[i][r] = z[i]
		}
	}
	return m
}

// fold returns the matrix (N × raw) that maps the raw outputs to the values of
// the actions. It is linear, so a head with it is one linear layer; it is not
// used with a support, whose values are not linear in the outputs.
func (s netShape) fold() [][]float64 {
	m := make([][]float64, s.actions)
	for a := range m {
		m[a] = make([]float64, s.raw)
	}
	e := make([]float64, s.raw)
	z := make([]float64, s.z)
	q := make([]float64, s.actions)
	for r := range s.raw {
		clear(e)
		e[r] = 1
		s.toZ(e, z)
		s.qFromZ(z, q)
		for a := range s.actions {
			m[a][r] = q[a]
		}
	}
	return m
}

// netLearner is the trunk-and-head learner of the dueling, distributional and
// noisy variants. The trunk is the hidden layers of the network; the head is its
// output layer, which computes the raw outputs. Noisy networks add the noise term
// of the head: its weights are μ + σ ⊙ (ε_out ε_inᵀ), its bias μ + σ ⊙ ε_out, with
// factorised Gaussian noise ε (Fortunato et al., 2018). The noise is sampled once
// per update and once per action.
type netLearner struct {
	shape    netShape
	trunk    *nn.Network
	head     *nn.Network
	features int

	noisy      bool
	sigW, sigB []float64 // σ of the head weights (raw × features) and biases (raw)
	epsIn      []float64 // factorised noise of the inputs
	epsOut     []float64 // factorised noise of the outputs
	sigOpt     nn.Optimizer
}

// newNetLearner builds the trunk and the head from one randomly initialized network.
func newNetLearner(cfg Config, inputs, actions int, rng *rand.Rand) (*netLearner, error) {
	shape := newShape(actions, max(cfg.Quantiles, cfg.Atoms), cfg.Dueling, cfg.support())
	full, err := nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           cfg.Hidden,
		Outputs:          shape.raw,
		HiddenActivation: nn.ReLU,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
	if err != nil {
		return nil, fmt.Errorf("dqn: network: %w", err)
	}
	last := len(full.Layers) - 1
	n := &netLearner{
		shape:    shape,
		trunk:    &nn.Network{Layers: full.Layers[:last]},
		head:     &nn.Network{Layers: full.Layers[last:]},
		features: cfg.Hidden[len(cfg.Hidden)-1],
		noisy:    cfg.Noisy,
	}
	if n.noisy {
		f, r := n.features, shape.raw
		n.sigW = make([]float64, r*f)
		n.sigB = make([]float64, r)
		for i := range n.sigW {
			n.sigW[i] = cfg.NoisySigma / math.Sqrt(float64(f))
		}
		for i := range n.sigB {
			n.sigB[i] = cfg.NoisySigma / math.Sqrt(float64(r))
		}
		n.epsIn = make([]float64, f)
		n.epsOut = make([]float64, r)
		n.sigOpt = nn.DefaultAdam()
	}
	return n, nil
}

// sampleNoise draws the factorised noise of the head.
func (n *netLearner) sampleNoise(rng *rand.Rand) {
	for i := range n.epsIn {
		n.epsIn[i] = noiseFunc(rng.NormFloat64())
	}
	for i := range n.epsOut {
		n.epsOut[i] = noiseFunc(rng.NormFloat64())
	}
}

// noiseFunc is f(x) = sign(x)·√|x|, which makes the factorised noise.
func noiseFunc(x float64) float64 {
	return math.Copysign(math.Sqrt(math.Abs(x)), x)
}

// raw returns the raw outputs of the head for the features h, with the noise term
// if noise is set.
func (n *netLearner) raw(h []float64, noise bool) ([]float64, error) {
	out, err := n.head.Predict(h)
	if err != nil {
		return nil, err
	}
	if noise && n.noisy {
		f := n.features
		for r := range out {
			row := n.sigW[r*f : (r+1)*f]
			eo := n.epsOut[r]
			for j, w := range row {
				out[r] += w * eo * n.epsIn[j] * h[j]
			}
			out[r] += n.sigB[r] * eo
		}
	}
	return out, nil
}

// zValues returns the quantile values for the features h.
func (n *netLearner) zValues(h []float64, noise bool) ([]float64, error) {
	raw, err := n.raw(h, noise)
	if err != nil {
		return nil, err
	}
	z := make([]float64, n.shape.z)
	n.shape.toZ(raw, z)
	return z, nil
}

func (n *netLearner) greedy(obs []float64, m []bool) (int, error) {
	h, err := n.trunk.Predict(obs)
	if err != nil {
		return 0, err
	}
	z, err := n.zValues(h, false)
	if err != nil {
		return 0, err
	}
	return n.shape.best(z, m), nil
}

func (n *netLearner) noisyAct(obs []float64, m []bool, rng *rand.Rand) (int, error) {
	if !n.noisy {
		return n.greedy(obs, m)
	}
	n.sampleNoise(rng)
	h, err := n.trunk.Predict(obs)
	if err != nil {
		return 0, err
	}
	z, err := n.zValues(h, true)
	if err != nil {
		return 0, err
	}
	return n.shape.best(z, m), nil
}

func (n *netLearner) clone() learner {
	c := &netLearner{
		shape:    n.shape,
		trunk:    n.trunk.Clone(),
		head:     n.head.Clone(),
		features: n.features,
		noisy:    n.noisy,
	}
	if n.noisy {
		c.sigW = slices.Clone(n.sigW)
		c.sigB = slices.Clone(n.sigB)
		c.epsIn = slices.Clone(n.epsIn)
		c.epsOut = slices.Clone(n.epsOut)
	}
	return c
}

func (n *netLearner) blend(src learner, tau float64) error {
	s, ok := src.(*netLearner)
	if !ok {
		return errors.New("dqn: blend of different learners")
	}
	if err := n.trunk.Blend(s.trunk, tau); err != nil {
		return err
	}
	if err := n.head.Blend(s.head, tau); err != nil {
		return err
	}
	if n.noisy {
		blendSlice(n.sigW, s.sigW, tau)
		blendSlice(n.sigB, s.sigB, tau)
	}
	return nil
}

func blendSlice(p, q []float64, tau float64) {
	for i := range p {
		p[i] = (1-tau)*p[i] + tau*q[i]
	}
}

// export folds the head into one linear layer with one output per action, which
// is the mean of the quantiles of every action. The noise is not part of it. A
// categorical learner has no such network; its export is categorical.
func (n *netLearner) export() (*nn.Network, error) {
	if n.shape.support != nil {
		return nil, errors.New("dqn: a categorical value function is not one network; use Result.Categorical")
	}
	return n.linearHead(n.shape.fold()), nil
}

// categorical returns the trunk with the head folded to the N·K logits, and the
// support. The noise is not part of it.
func (n *netLearner) categorical() *Categorical {
	return &Categorical{Net: n.linearHead(n.shape.zMatrix()), Support: slices.Clone(n.shape.support)}
}

// linearHead returns the trunk followed by one linear layer: the head's raw
// outputs mapped by fold (outputs × raw).
func (n *netLearner) linearHead(fold [][]float64) *nn.Network {
	f, actions, raw := n.features, len(fold), n.shape.raw
	head := n.head.Layers[0]
	w := make([]float64, actions*f)
	b := make([]float64, actions)
	for a := range actions {
		for r := range raw {
			c := fold[a][r]
			if c == 0 {
				continue
			}
			b[a] += c * head.Biases[r]
			row := head.Weights[r*f : (r+1)*f]
			out := w[a*f : (a+1)*f]
			for j := range out {
				out[j] += c * row[j]
			}
		}
	}
	net := n.trunk.Clone()
	net.Layers = append(net.Layers, &nn.Layer{
		Inputs:     f,
		Outputs:    actions,
		Weights:    w,
		Biases:     b,
		Activation: nn.Linear,
	})
	return net
}

// quantileGradient returns, for the quantile values z of the action taken, the
// gradient of the quantile Huber loss with respect to them, and the mean
// distance of the predictions to the targets (for the priority). Quantile j has
// level τ = (2j+1)/(2K). The loss of one pair (prediction, target) is
// |τ − 1{u<0}|·Huber(u) with u = target − prediction, and its gradient with
// respect to the prediction is −|τ − 1{u<0}|·clip(u, −κ, κ).
func quantileGradient(z []float64, ys []float64, k int, w float64, dz []float64) float64 {
	K := float64(k)
	var spread float64
	for j := range k {
		pred := z[j]
		tau := (2*float64(j) + 1) / (2 * K)
		var g, mean float64
		for _, y := range ys {
			u := y - pred
			ind := 0.0
			if u < 0 {
				ind = 1
			}
			g += math.Abs(tau-ind) * math.Max(-quantileKappa, math.Min(quantileKappa, u))
			mean += y
		}
		dz[j] = -w * g / (K * K)
		spread += math.Abs(mean/K - pred)
	}
	return spread / K
}

// learn makes one update: the targets are the stored return plus the discounted
// values of the next state from the target learner, the loss is the Huber loss
// (one quantile) or the quantile Huber loss, and the gradient goes through the
// head to the trunk.
func (n *netLearner) learn(batch []transition.Transition, weights []float64, target learner, lp learnParams) ([]float64, error) {
	t, ok := target.(*netLearner)
	if !ok {
		return nil, errors.New("dqn: target of a different learner")
	}
	cnt := len(batch)
	s := n.shape
	k := s.quantiles
	if n.noisy {
		n.sampleNoise(lp.rng)
	}
	if t.noisy {
		t.sampleNoise(lp.rng)
	}

	states := make([][]float64, cnt)
	hs := make([][]float64, cnt)
	for i, tr := range batch {
		states[i] = tr.State
		h, err := n.trunk.Predict(tr.State)
		if err != nil {
			return nil, err
		}
		hs[i] = h
	}

	ys := make([][]float64, cnt)
	for i, tr := range batch {
		ys[i] = make([]float64, k)
		if tr.Done {
			if s.support != nil {
				project(ys[i], s.support, nil, tr.Reward, 0)
				continue
			}
			for j := range ys[i] {
				ys[i][j] = tr.Reward
			}
			continue
		}
		hn, err := t.trunk.Predict(tr.NextState)
		if err != nil {
			return nil, err
		}
		zt, err := t.zValues(hn, t.noisy)
		if err != nil {
			return nil, err
		}
		var nextMask []bool
		if lp.mask != nil {
			nextMask = lp.mask(tr.NextState)
		}
		a := s.best(zt, nextMask)
		if lp.double {
			ho, err := n.trunk.Predict(tr.NextState)
			if err != nil {
				return nil, err
			}
			zo, err := n.zValues(ho, n.noisy)
			if err != nil {
				return nil, err
			}
			a = s.best(zo, nextMask)
		}
		if s.support != nil {
			project(ys[i], s.support, softmax(zt[a*k:(a+1)*k]), tr.Reward, lp.gamma)
			continue
		}
		for j := range k {
			ys[i][j] = tr.Reward + lp.gamma*zt[a*k+j]
		}
	}

	dR := make([][]float64, cnt)
	errs := make([]float64, cnt)
	z := make([]float64, s.z)
	dz := make([]float64, s.z)
	for i, tr := range batch {
		raw, err := n.raw(hs[i], n.noisy)
		if err != nil {
			return nil, err
		}
		s.toZ(raw, z)
		a := int(tr.Action[0])
		clear(dz)
		w := weights[i]
		switch {
		case s.support != nil:
			errs[i] = categoricalGradient(z[a*k:(a+1)*k], ys[i], w, dz[a*k:(a+1)*k])
		case k == 1:
			e := z[a] - ys[i][0]
			g, _ := huberGradient(e, lp.huber)
			dz[a] = w * g
			errs[i] = e
		default:
			errs[i] = quantileGradient(z[a*k:(a+1)*k], ys[i], k, w, dz[a*k:(a+1)*k])
		}
		dR[i] = make([]float64, s.raw)
		s.toRaw(dz, dR[i])
	}

	// The gradient with respect to the trunk's features, through the head and the
	// noise term, taken before the head changes.
	f := n.features
	headW := n.head.Layers[0].Weights
	dH := make([][]float64, cnt)
	for i := range cnt {
		dh := make([]float64, f)
		for r, g := range dR[i] {
			row := headW[r*f : (r+1)*f]
			for j, w := range row {
				dh[j] += w * g
			}
			if n.noisy {
				eo := n.epsOut[r] * g
				srow := n.sigW[r*f : (r+1)*f]
				for j := range dh {
					dh[j] += srow[j] * eo * n.epsIn[j]
				}
			}
		}
		dH[i] = dh
	}

	trunkGrad := func(idx int, y, dz []float64) float64 {
		nn.ReLU.Backward(y, dH[idx], dz)
		return 0
	}
	if _, err := n.trunk.TrainBatchGradient(states, trunkGrad, lp.step); err != nil {
		return nil, fmt.Errorf("dqn: trunk: %w", err)
	}
	headGrad := func(idx int, _, dz []float64) float64 {
		copy(dz, dR[idx])
		return 0
	}
	if _, err := n.head.TrainBatchGradient(hs, headGrad, lp.step); err != nil {
		return nil, fmt.Errorf("dqn: head: %w", err)
	}

	if n.noisy {
		gW := make([]float64, len(n.sigW))
		gB := make([]float64, len(n.sigB))
		inv := 1 / float64(cnt)
		for i := range cnt {
			for r, g := range dR[i] {
				g *= inv
				gB[r] += g * n.epsOut[r]
				row := gW[r*f : (r+1)*f]
				for j := range row {
					row[j] += g * n.epsOut[r] * n.epsIn[j] * hs[i][j]
				}
			}
		}
		clipNorm(lp.step.ClipNorm, gW, gB)
		n.sigOpt.Step(0, n.sigW, gW, lp.step.LearningRate)
		n.sigOpt.Step(1, n.sigB, gB, lp.step.LearningRate)
	}
	return errs, nil
}

// clipNorm rescales the gradients so that their joint L2 norm is at most max.
// Zero or negative max disables it.
func clipNorm(max float64, grads ...[]float64) {
	if max <= 0 {
		return
	}
	var sq float64
	for _, g := range grads {
		for _, v := range g {
			sq += v * v
		}
	}
	norm := math.Sqrt(sq)
	if norm <= max {
		return
	}
	scale := max / norm
	for _, g := range grads {
		for i := range g {
			g[i] *= scale
		}
	}
}
