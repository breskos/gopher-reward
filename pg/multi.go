package pg

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/mask"
)

// A multi-discrete policy has one categorical distribution per dimension of the
// action. The actor's output holds the logits of all of them, one block per
// dimension: block k has sizes[k] logits. The dimensions are chosen
// independently given the observation, so the log-probability of an action is
// the sum of the log-probabilities of its choices, and the entropy and the KL
// divergence are the sums over the blocks.

// newMultiActor returns a network that maps an observation to the logits of
// every block, with a linear output; blockSoftmax turns them into
// probabilities.
func newMultiActor(inputs int, sizes []int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	total := 0
	for _, n := range sizes {
		total += n
	}
	return nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           hidden,
		Outputs:          total,
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
}

// blockSoftmax writes the softmax of every block of the logits y into out,
// which it allocates when nil or short, and returns it.
func blockSoftmax(y []float64, sizes []int, out []float64) []float64 {
	if len(out) < len(y) {
		out = make([]float64, len(y))
	}
	out = out[:len(y)]
	off := 0
	for _, n := range sizes {
		b := y[off : off+n]
		top := math.Inf(-1)
		for _, v := range b {
			top = math.Max(top, v)
		}
		sum := 0.0
		for j, v := range b {
			e := math.Exp(v - top)
			out[off+j] = e
			sum += e
		}
		for j := range b {
			out[off+j] /= sum
		}
		off += n
	}
	return out
}

// multiLogp returns the log-probability of the choices a under the block
// probabilities p.
func multiLogp(p []float64, sizes []int, a []float64) float64 {
	lp, off := 0.0, 0
	for k, n := range sizes {
		lp += logp(p[off:off+n], int(a[k]))
		off += n
	}
	return lp
}

// multiGrad is grad for a multi-discrete policy. With respect to the logits of
// block k the log-probability has the derivative 1[j = a_k] − p_j, and the
// entropy of the block −p_j (log p_j + H_k); the surrogate's coefficient is
// shared by all blocks, since it depends on the joint probability.
func (h *polHead) multiGrad(i int, y, dz []float64, beta float64) float64 {
	p := h.blockPolicy(i, y)
	a := h.steps[i].Vector
	loss, off := 0.0, 0
	for _, n := range h.blocks {
		hk := entropy(p[off : off+n])
		loss -= beta * hk
		for j := off; j < off+n; j++ {
			dz[j] += beta * p[j] * (math.Log(math.Max(p[j], minProb)) + hk)
		}
		off += n
	}
	l2, c, active := surrogate(h.method, multiLogp(p, h.blocks, a), h.steps[i].LogProb, h.adv[i], h.eps)
	loss += l2
	if active {
		off = 0
		for k, n := range h.blocks {
			for j := range n {
				dz[off+j] -= c * (indicator(j, int(a[k])) - p[off+j])
			}
			off += n
		}
	}
	return loss
}

// multiKL returns the KL divergence from the block probabilities po to pn, the
// sum over the blocks. When dz is not nil it also writes the gradient with
// respect to the logits of pn, which is pn − po in every block.
func multiKL(po, pn, dz []float64) float64 {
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

// checkBlockMask checks a mask of a multi-discrete space: one entry per choice
// of every dimension, and an allowed choice in each.
func checkBlockMask(m []bool, sizes []int) error {
	if err := mask.CheckBlocks(m, sizes); err != nil {
		return fmt.Errorf("pg: %w", err)
	}
	return nil
}

// maskBlocks restricts every block of the probabilities p to its allowed
// choices, in place, and returns p. The mask has passed checkBlockMask.
func maskBlocks(p []float64, sizes []int, m []bool) []float64 {
	off := 0
	for _, n := range sizes {
		copy(p[off:off+n], mask.Renormalize(p[off:off+n], m[off:off+n]))
		off += n
	}
	return p
}

// MaskedMultiGreedy is MultiGreedy restricted, in every dimension, to the
// allowed choices of the mask, laid out as Config.ActionMask describes. It is
// the policy to evaluate after a multi-discrete run with an ActionMask. A mask
// that does not fit the space gives the first choice of every dimension.
func MaskedMultiGreedy(actor *nn.Network, sizes []int, allowed func(obs []float64) []bool) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		out := make([]float64, len(sizes))
		y, err := actor.Predict(obs)
		if err != nil {
			return out
		}
		m := allowed(obs)
		if checkBlockMask(m, sizes) != nil || len(y) != len(m) {
			return out
		}
		off := 0
		for k, n := range sizes {
			out[k] = float64(mask.Greedy(y[off:off+n], m[off:off+n]))
			off += n
		}
		return out
	}
}

// MultiGreedy returns the policy of a multi-discrete actor that plays, in every
// dimension, the most probable choice, in the form eval.Run takes. sizes is
// the number of choices of each dimension, as the action space gives it.
func MultiGreedy(actor *nn.Network, sizes []int) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		out := make([]float64, len(sizes))
		y, err := actor.Predict(obs)
		if err != nil {
			return out
		}
		off := 0
		for k, n := range sizes {
			if off+n > len(y) {
				return make([]float64, len(sizes))
			}
			out[k] = float64(nn.ArgMax(y[off : off+n]))
			off += n
		}
		return out
	}
}
