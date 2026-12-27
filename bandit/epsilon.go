package bandit

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-reward/internal/cfgerr"
)

// EpsilonGreedy picks the action with the best predicted reward and, with
// probability epsilon, a uniformly random action instead. Its probability of
// action a is (1-epsilon)·[a is greedy] + epsilon/K. It is the simplest learner
// and the natural logging policy for off-policy evaluation, since every action
// has a positive probability.
type EpsilonGreedy struct {
	base
	epsilon float64
}

// NewEpsilonGreedy returns an epsilon-greedy learner. epsilon must be in [0, 1].
func NewEpsilonGreedy(cfg Config, epsilon float64) (*EpsilonGreedy, error) {
	if math.IsNaN(epsilon) || epsilon < 0 || epsilon > 1 {
		return nil, cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: epsilon must be in [0, 1], the exploration rate, got %v; 0.1 is a common choice", epsilon))
	}
	b, err := newBase(cfg)
	if err != nil {
		return nil, err
	}
	return &EpsilonGreedy{base: b, epsilon: epsilon}, nil
}

// Epsilon returns the exploration rate.
func (e *EpsilonGreedy) Epsilon() float64 { return e.epsilon }

// Act chooses an action for the context x.
func (e *EpsilonGreedy) Act(x []float64) (Choice, error) {
	if err := e.checkContext(x); err != nil {
		return Choice{}, err
	}
	est, err := e.Estimate(x)
	if err != nil {
		return Choice{}, err
	}
	greedy := argmax(est)
	action := greedy
	if e.rng.Float64() < e.epsilon {
		action = e.rng.IntN(e.actions)
	}
	return Choice{Action: action, Probability: e.prob(action, greedy)}, nil
}

// Probabilities returns the probability of every action in the context x.
func (e *EpsilonGreedy) Probabilities(x []float64) ([]float64, error) {
	if err := e.checkContext(x); err != nil {
		return nil, err
	}
	est, err := e.Estimate(x)
	if err != nil {
		return nil, err
	}
	greedy := argmax(est)
	out := make([]float64, e.actions)
	for a := range out {
		out[a] = e.prob(a, greedy)
	}
	return out, nil
}

func (e *EpsilonGreedy) prob(action, greedy int) float64 {
	p := e.epsilon / float64(e.actions)
	if action == greedy {
		p += 1 - e.epsilon
	}
	return p
}
