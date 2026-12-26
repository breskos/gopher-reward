package pg

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/must"
)

// The constants of the trust-region step. The conjugate gradient solves
// F x = g with the Fisher matrix F, damped by trpoDamping so the solve stays
// stable where the Fisher matrix is nearly singular. The Fisher-vector product
// is a finite difference of the KL gradient, with the step trpoFDStep.
const (
	trpoDamping   = 0.1
	trpoCGSteps   = 10
	trpoCGTol     = 1e-10
	trpoBacktrack = 10  // the line search tries decay^0 … decay^(trpoBacktrack−1) of the full step
	trpoDecay     = 0.8 // the shrink factor of the line search
	trpoFDStep    = 1e-4
)

// trpoUpdate makes one trust-region policy step and fits the critic on the
// rollout. The policy step follows the natural gradient of the surrogate
// loss −mean(π/π_old · A), limited so that the mean KL divergence between the
// old and the new policy does not exceed cfg.MaxKL, and kept only when the
// surrogate improves and the limit holds. It returns the mean entropy before
// the step, the KL divergence of the accepted step (zero when none was
// accepted) and the number of critic passes.
func trpoUpdate(cfg Config, beta float64, h *polHead, returns []float64,
	actor, critic *nn.Network, criticStep nn.Step, rng *rand.Rand) (float64, float64, int, error) {
	n := len(h.steps)
	xs := make([][]float64, n)
	for i, s := range h.steps {
		xs[i] = s.Obs
	}

	// The old outputs define the old policy for every step of the rollout.
	oldY := make([][]float64, n)
	entropyMean := 0.0
	pred := infer.NewCache()
	for i, x := range xs {
		y, err := pred.Predict(actor, x) // the observations have the size of the actor's input
		must.OK(err)
		oldY[i] = append([]float64(nil), y...)
		entropyMean += h.entropy(i, y)
	}
	entropyMean /= float64(n)

	theta := params(actor)
	scratch := actor.Clone()

	// The gradient of the surrogate loss at the old parameters. At the old
	// parameters the ratio is one, so the loss is the policy gradient loss.
	gLoss, err := meanGradient(scratch, theta, xs, func(i int, y, dz []float64) float64 {
		return h.grad(i, y, dz, beta)
	})
	if err != nil {
		return entropyMean, 0, 0, err
	}
	// The KL gradient at the old parameters, which the Fisher products subtract.
	// The gradient of the surrogate at the same parameters came out finite, and
	// the KL gradient of the same network on the same inputs is bounded.
	kl0, err := meanGradient(scratch, theta, xs, func(i int, y, dz []float64) float64 {
		return h.klAt(i, oldY[i], y, dz)
	})
	must.OK(err)

	fisher := func(v []float64) ([]float64, error) {
		return fisherVector(scratch, theta, v, xs, h, oldY, kl0)
	}

	klAccepted := 0.0
	x, err := conjugateGradient(fisher, gLoss, trpoCGSteps)
	if err != nil {
		return entropyMean, 0, 0, err
	}
	fx, err := fisher(x)
	if err != nil {
		return entropyMean, 0, 0, err
	}
	if xfx := dot(x, fx); xfx > 0 {
		// The full step has KL divergence cfg.MaxKL under the quadratic model.
		scale := math.Sqrt(2 * cfg.MaxKL / xfx)
		trial := actor.Clone()
		loss0, _, err := surrogateAt(trial, theta, xs, h, oldY)
		if err != nil {
			return entropyMean, 0, 0, err
		}
		cand := make([]float64, len(theta))
		for j := range trpoBacktrack {
			frac := math.Pow(trpoDecay, float64(j))
			for k := range cand {
				cand[k] = theta[k] - frac*scale*x[k]
			}
			loss, kl, err := surrogateAt(trial, cand, xs, h, oldY)
			if err != nil {
				return entropyMean, 0, 0, err
			}
			if loss < loss0 && kl <= cfg.MaxKL {
				setParams(actor, cand)
				klAccepted = kl
				break
			}
		}
	}

	epochs, err := fitCritic(cfg, xs, returns, critic, criticStep, rng)
	return entropyMean, klAccepted, epochs, err
}

// fisherVector returns the Fisher-vector product F v plus the damping, where F
// is the Hessian of the mean KL divergence at the parameters theta. It is the
// finite difference of the KL gradient along v, and kl0 is that gradient at
// theta. The network scratch is overwritten.
func fisherVector(scratch *nn.Network, theta, v []float64, xs [][]float64, h *polHead, oldY [][]float64, kl0 []float64) ([]float64, error) {
	out := make([]float64, len(v))
	size := norm(v)
	if size == 0 {
		return out, nil
	}
	p := make([]float64, len(theta))
	for j := range p {
		p[j] = theta[j] + trpoFDStep*v[j]/size
	}
	g, err := meanGradient(scratch, p, xs, func(i int, y, dz []float64) float64 {
		return h.klAt(i, oldY[i], y, dz)
	})
	if err != nil {
		return nil, err
	}
	for j := range out {
		out[j] = size*(g[j]-kl0[j])/trpoFDStep + trpoDamping*v[j]
	}
	return out, nil
}

// fitCritic regresses the critic onto the returns for cfg.Epochs passes over
// the rollout in shuffled minibatches, and returns the number of passes.
func fitCritic(cfg Config, xs [][]float64, returns []float64, critic *nn.Network,
	criticStep nn.Step, rng *rand.Rand) (int, error) {
	n := len(xs)
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	var (
		mbXs    [][]float64
		targets [][]float64
	)
	for epoch := range cfg.Epochs {
		rng.Shuffle(n, func(i, j int) { order[i], order[j] = order[j], order[i] })
		for start := 0; start < n; start += cfg.MiniBatch {
			end := min(start+cfg.MiniBatch, n)
			mbXs = mbXs[:0]
			targets = targets[:0]
			for _, i := range order[start:end] {
				mbXs = append(mbXs, xs[i])
				targets = append(targets, []float64{returns[i]})
			}
			if _, err := critic.TrainBatchWith(mbXs, targets, criticStep); err != nil {
				return epoch, err
			}
		}
	}
	return cfg.Epochs, nil
}

// surrogateAt returns the surrogate loss −mean(π/π_old · A) and the mean KL
// divergence from the old policy when the network trial holds the parameters p.
func surrogateAt(trial *nn.Network, p []float64, xs [][]float64, h *polHead, oldY [][]float64) (float64, float64, error) {
	setParams(trial, p)
	loss, kl := 0.0, 0.0
	pred := infer.NewCache()
	for i, x := range xs {
		y, err := pred.Predict(trial, x) // the observations have the size of the actor's input
		must.OK(err)
		ratio := math.Exp(h.logp(i, y) - h.steps[i].LogProb)
		loss -= ratio * h.adv[i]
		kl += h.klAt(i, oldY[i], y, nil)
	}
	n := float64(len(xs))
	return loss / n, kl / n, nil
}

// klAt returns the KL divergence from the policy with outputs oldY to the
// policy with outputs y, for step i. When dz is not nil it also writes the
// gradient with respect to the outputs of y. For a softmax the gradient is
// the difference of the distributions; for a Gaussian it is taken with
// respect to the mean and the log standard deviation.
func (h *polHead) klAt(i int, oldY, y, dz []float64) float64 {
	if h.blocks != nil {
		return multiKL(blockSoftmax(oldY, h.blocks, nil), blockSoftmax(y, h.blocks, nil), dz)
	}
	if h.dim == 0 {
		po := h.policy(i, oldY)
		pn := h.policy(i, y)
		kl := 0.0
		for k := range po {
			if po[k] > 0 {
				kl += po[k] * (math.Log(math.Max(po[k], minProb)) - math.Log(math.Max(pn[k], minProb)))
			}
			if dz != nil {
				dz[k] = pn[k] - po[k]
			}
		}
		return kl
	}
	d := h.dim
	kl := 0.0
	for j := range d {
		mo, so := oldY[j], clampLogStd(oldY[d+j])
		m, s := y[j], clampLogStd(y[d+j])
		inv := math.Exp(-s) // 1/σ
		dm := mo - m
		varRatio := math.Exp(2 * (so - s)) // σ_old²/σ²
		meanTerm := dm * dm * inv * inv    // (μ_old − μ)²/σ²
		kl += s - so + 0.5*(varRatio+meanTerm) - 0.5
		if dz != nil {
			dz[j] = -dm * inv * inv
			dz[d+j] = 0
			if y[d+j] >= logStdMin && y[d+j] <= logStdMax {
				dz[d+j] = 1 - varRatio - meanTerm
			}
		}
	}
	return kl
}

// meanGradient returns the gradient of the mean loss defined by grad at the
// parameters p. The network scratch is set to p and takes one plain gradient
// step with learning rate one, so the parameters it moves by are the gradient.
func meanGradient(scratch *nn.Network, p []float64, xs [][]float64, grad nn.Gradient) ([]float64, error) {
	setParams(scratch, p)
	if _, err := scratch.TrainBatchGradient(xs, grad, nn.Step{Optimizer: nn.SGD(), LearningRate: 1}); err != nil {
		return nil, err
	}
	after := params(scratch)
	g := make([]float64, len(p))
	for j := range g {
		g[j] = p[j] - after[j]
	}
	return g, nil
}

// conjugateGradient solves A x = b for a symmetric positive definite operator
// A given as mul, with at most iters iterations.
func conjugateGradient(mul func([]float64) ([]float64, error), b []float64, iters int) ([]float64, error) {
	x := make([]float64, len(b))
	r := append([]float64(nil), b...)
	p := append([]float64(nil), b...)
	rr := dot(r, r)
	for range iters {
		if rr < trpoCGTol {
			break
		}
		ap, err := mul(p)
		if err != nil {
			return nil, err
		}
		pap := dot(p, ap)
		if !(pap > 0) {
			break
		}
		alpha := rr / pap
		for j := range x {
			x[j] += alpha * p[j]
			r[j] -= alpha * ap[j]
		}
		rrNew := dot(r, r)
		beta := rrNew / rr
		for j := range p {
			p[j] = r[j] + beta*p[j]
		}
		rr = rrNew
	}
	return x, nil
}

// params returns the weights and the biases of every layer of the network in
// one vector, layer by layer.
func params(n *nn.Network) []float64 {
	var out []float64
	for _, l := range n.Layers {
		out = append(out, l.Weights...)
		out = append(out, l.Biases...)
	}
	return out
}

// setParams writes the vector p, in the order of params, into the network.
func setParams(n *nn.Network, p []float64) {
	k := 0
	for _, l := range n.Layers {
		k += copy(l.Weights, p[k:])
		k += copy(l.Biases, p[k:])
	}
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func norm(a []float64) float64 {
	return math.Sqrt(dot(a, a))
}
