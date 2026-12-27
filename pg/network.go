package pg

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/space"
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

// newGaussianActor returns a network that maps an observation to the mean and
// the log standard deviation of each action dimension, as one output vector of
// length 2·dim with the means first.
func newGaussianActor(inputs, dim int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           hidden,
		Outputs:          2 * dim,
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
}

// newMeanActor returns a network that maps an observation to the mean of each
// action dimension, for the state-dependent noise of Config.GSDE.
func newMeanActor(inputs, dim int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           hidden,
		Outputs:          dim,
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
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

// MaskedGreedy is Greedy restricted to the allowed actions of mask. It is the
// policy to evaluate after training with Config.ActionMask.
func MaskedGreedy(actor *nn.Network, allowed func(obs []float64) []bool) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		p, err := actor.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		m := allowed(obs)
		if mask.Check(m, len(p)) != nil {
			return []float64{0}
		}
		return []float64{float64(mask.Greedy(p, m))}
	}
}

// Mean returns the deterministic policy of a Gaussian actor: the mean of its
// action, clipped to the bounds of the action space. It is the policy to
// evaluate after training, since the sampled policy explores.
func Mean(actor *nn.Network, box space.Box) func(obs []float64) []float64 {
	lo, hi := box.Low(), box.High()
	dim := box.Dim()
	return func(obs []float64) []float64 {
		y, err := actor.Predict(obs)
		out := make([]float64, dim)
		if err != nil {
			return out
		}
		for j := range dim {
			out[j] = math.Min(math.Max(y[j], lo[j]), hi[j])
		}
		return out
	}
}
