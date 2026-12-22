package pg

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
)

// newActor returns a network that maps an observation to the probabilities of
// the actions with a softmax output.
func newActor(inputs, actions int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           hidden,
		Outputs:          actions,
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Softmax,
		Rand:             rng,
	})
}

// newCritic returns a network that maps an observation to a value estimate.
func newCritic(inputs int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           hidden,
		Outputs:          1,
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
}

// minProb bounds probabilities away from zero before a logarithm is taken.
const minProb = 1e-12

// logp returns the log-probability of action a under the distribution p.
func logp(p []float64, a int) float64 {
	return math.Log(math.Max(p[a], minProb))
}

// entropy returns the entropy of the distribution p in nats.
func entropy(p []float64) float64 {
	h := 0.0
	for _, v := range p {
		if v > 0 {
			h -= v * math.Log(math.Max(v, minProb))
		}
	}
	return h
}

// policyGradient returns the gradient of the policy loss with respect to the
// logits of a softmax output, for one step with action a, advantage adv and
// entropy bonus beta.
//
// For A2C the loss is −adv·log π(a) − beta·H(π). For PPO, with the probability
// ratio r = π(a)/π_old(a) and the clipping range eps, the loss is
// −min(r·adv, clip(r, 1−eps, 1+eps)·adv) − beta·H(π): the policy term has no
// gradient where the clipped term is the smaller one.
//
// The function writes the gradient into dz, which must be zero on entry, and
// returns the loss of the step.
func policyGradient(m Method, p []float64, a int, adv, oldLogp, eps, beta float64, dz []float64) float64 {
	lp := logp(p, a)
	h := entropy(p)
	loss := -beta * h

	// Gradient of the entropy term with respect to the logits.
	for i, pi := range p {
		dz[i] += beta * pi * (math.Log(math.Max(pi, minProb)) + h)
	}

	ratio := math.Exp(lp - oldLogp)
	switch m {
	case PPO:
		outside := ratio < 1-eps || ratio > 1+eps
		// Inside the range the unclipped term always wins the minimum. Outside
		// it only the unclipped term can win, and only on the side that the
		// sign of the advantage pushes towards.
		active := !outside || (adv >= 0 && ratio < 1+eps) || (adv < 0 && ratio > 1-eps)
		surrogate := ratio * adv
		if outside {
			clip := math.Min(math.Max(ratio, 1-eps), 1+eps)
			surrogate = math.Min(surrogate, clip*adv)
		}
		loss -= surrogate
		if active {
			// d(−r·adv)/dz_i = −r·adv·(δ_ia − p_i)
			for i, pi := range p {
				dz[i] -= ratio * adv * (indicator(i, a) - pi)
			}
		}
	default: // A2C
		loss -= adv * lp
		for i, pi := range p {
			dz[i] -= adv * (indicator(i, a) - pi)
		}
	}
	return loss
}

func indicator(i, a int) float64 {
	if i == a {
		return 1
	}
	return 0
}

// Greedy returns the policy that always plays the most probable action of the
// actor, in the form eval.Run takes. It is the policy to evaluate after
// training, since the sampled policy explores.
func Greedy(actor *nn.Network) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		p, err := actor.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		return []float64{float64(nn.ArgMax(p))}
	}
}
