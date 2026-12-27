package pg

import (
	"math"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/rollout"
)

// Log standard deviations of a Gaussian policy are kept in this range. Outside
// it the gradient with respect to the log standard deviation is zero, so the
// policy neither collapses to a point nor spreads to infinity.
const (
	logStdMin = -5.0
	logStdMax = 2.0
)

const log2Pi = 1.8378770664093453 // log(2π)

// polHead computes, for one step of a rollout, the log-probability of the
// action taken, the entropy of the policy and the gradient of the policy loss
// with respect to the actor's output. A discrete policy has a softmax output
// and an action index; a Gaussian policy (dim > 0) has the output
// [mean…, log std…] and the sampled action vector.
type polHead struct {
	steps  []rollout.Step
	adv    []float64
	method Method
	eps    float64
	dim    int         // action dimension of a Gaussian policy; 0 for a discrete one
	blocks []int       // choices of each dimension of a multi-discrete policy; nil otherwise
	masks  [][]bool    // the allowed actions of each step of a discrete policy; nil for none
	sde    *sdeState   // the state-dependent noise of a Gaussian policy; nil without GSDE
	body   *nn.Network // with sde: the actor without its last layer, giving the features
}

// features returns the features z of step i under the current actor, for the
// state-dependent noise.
func (h *polHead) features(i int) []float64 {
	z, err := h.body.Predict(h.steps[i].Obs)
	must.OK(err) // the observation was accepted by the actor in the rollout
	return z
}

// sdeGrad is grad for the state-dependent noise: the gradient with respect to
// the mean goes into dz, the one with respect to the log standard deviations
// into gs.
func (h *polHead) sdeGrad(i int, y, dz, gs []float64, beta float64) float64 {
	z := h.features(i)
	a := h.steps[i].Vector
	lp := h.sde.logp(y, a, z)
	loss, c, active := surrogate(h.method, lp, h.steps[i].LogProb, h.adv[i], h.eps)
	loss -= beta * h.sde.entropy(z)
	h.sde.grad(y, a, z, c, active, beta, dz, gs)
	return loss
}

// policy returns the distribution of step i under the actor's output y: the
// softmax restricted to the allowed actions when the step has a mask.
func (h *polHead) policy(i int, y []float64) []float64 {
	if h.masks == nil {
		return y
	}
	return mask.Renormalize(y, h.masks[i])
}

// blockPolicy returns the block probabilities of step i of a multi-discrete
// policy under the logits y, each block restricted to its allowed choices when
// the step has a mask.
func (h *polHead) blockPolicy(i int, y []float64) []float64 {
	p := blockSoftmax(y, h.blocks, nil)
	if h.masks == nil {
		return p
	}
	return maskBlocks(p, h.blocks, h.masks[i])
}

// grad writes d(loss)/d(output) of step i into dz, which must be zero on entry,
// and returns the loss of the step. y is the actor's output for the step.
func (h *polHead) grad(i int, y, dz []float64, beta float64) float64 {
	if h.blocks != nil {
		return h.multiGrad(i, y, dz, beta)
	}
	if h.dim == 0 {
		return discreteGrad(h.method, h.policy(i, y), h.steps[i].Action, h.adv[i], h.steps[i].LogProb, h.eps, beta, dz)
	}
	return h.gaussianGrad(i, y, dz, beta)
}

// logp returns the log-probability of the action of step i under output y.
func (h *polHead) logp(i int, y []float64) float64 {
	if h.blocks != nil {
		return multiLogp(h.blockPolicy(i, y), h.blocks, h.steps[i].Vector)
	}
	if h.dim == 0 {
		return logp(h.policy(i, y), h.steps[i].Action)
	}
	if h.sde != nil {
		return h.sde.logp(y, h.steps[i].Vector, h.features(i))
	}
	return gaussianLogp(y, h.steps[i].Vector, h.dim)
}

// entropy returns the entropy of the policy of step i with output y.
func (h *polHead) entropy(i int, y []float64) float64 {
	if h.blocks != nil {
		p := h.blockPolicy(i, y)
		e, off := 0.0, 0
		for _, n := range h.blocks {
			e += entropy(p[off : off+n])
			off += n
		}
		return e
	}
	if h.dim == 0 {
		return discreteEntropy(h.policy(i, y))
	}
	if h.sde != nil {
		return h.sde.entropy(h.features(i))
	}
	return gaussianEntropy(y, h.dim)
}

// surrogate returns the policy loss of one step with log-probability lp, and
// the coefficient c with d(loss)/d(log π) = −c. For PPO the loss is
// −min(r·adv, clip(r)·adv) with r = π/π_old and active reports whether the
// unclipped term wins, that is, whether the step has a gradient at all. For
// A2C the loss is −adv·log π and always active.
func surrogate(m Method, lp, old, adv, eps float64) (loss, c float64, active bool) {
	if m != PPO {
		return -adv * lp, adv, true
	}
	ratio := math.Exp(lp - old)
	outside := ratio < 1-eps || ratio > 1+eps
	// Inside the range the unclipped term always wins the minimum. Outside it
	// only the unclipped term can win, and only on the side that the sign of
	// the advantage pushes towards.
	active = !outside || (adv >= 0 && ratio < 1+eps) || (adv < 0 && ratio > 1-eps)
	s := ratio * adv
	if outside {
		clip := math.Min(math.Max(ratio, 1-eps), 1+eps)
		s = math.Min(s, clip*adv)
	}
	return -s, ratio * adv, active
}

// gaussianGrad is grad for a Gaussian policy. With z = (a − μ)/σ the
// log-probability has the derivatives d/dμ = z/σ and d/d(log σ) = z² − 1; the
// entropy has d/d(log σ) = 1.
func (h *polHead) gaussianGrad(i int, y, dz []float64, beta float64) float64 {
	d := h.dim
	a := h.steps[i].Vector
	lp := gaussianLogp(y, a, d)
	loss := -beta * gaussianEntropy(y, d)
	l2, c, active := surrogate(h.method, lp, h.steps[i].LogProb, h.adv[i], h.eps)
	loss += l2
	for j := range d {
		s := y[d+j]
		sc := clampLogStd(s)
		inv := math.Exp(-sc) // 1/σ
		z := (a[j] - y[j]) * inv
		if active {
			dz[j] += -c * z * inv
		}
		if s >= logStdMin && s <= logStdMax {
			g := -beta
			if active {
				g += -c * (z*z - 1)
			}
			dz[d+j] += g
		}
	}
	return loss
}

func clampLogStd(s float64) float64 {
	return math.Min(math.Max(s, logStdMin), logStdMax)
}

// gaussianLogp returns the log-density of the action a under the Gaussian with
// mean y[:d] and log standard deviation y[d:].
func gaussianLogp(y, a []float64, d int) float64 {
	lp := 0.0
	for j := range d {
		sc := clampLogStd(y[d+j])
		z := (a[j] - y[j]) * math.Exp(-sc)
		lp += -0.5*z*z - sc - 0.5*log2Pi
	}
	return lp
}

// gaussianEntropy returns the entropy of the Gaussian in nats.
func gaussianEntropy(y []float64, d int) float64 {
	h := 0.0
	for j := range d {
		h += clampLogStd(y[d+j]) + 0.5*(log2Pi+1)
	}
	return h
}

// discreteGrad is the discrete form of gaussianGrad for a softmax output.
func discreteGrad(m Method, p []float64, a int, adv, oldLogp, eps, beta float64, dz []float64) float64 {
	h := discreteEntropy(p)
	loss := -beta * h
	for i, pi := range p {
		dz[i] += beta * pi * (math.Log(math.Max(pi, minProb)) + h)
	}
	l2, c, active := surrogate(m, logp(p, a), oldLogp, adv, eps)
	loss += l2
	if active {
		for i, pi := range p {
			dz[i] -= c * (indicator(i, a) - pi)
		}
	}
	return loss
}

func discreteEntropy(p []float64) float64 { return entropy(p) }

func indicator(i, a int) float64 {
	if i == a {
		return 1
	}
	return 0
}
