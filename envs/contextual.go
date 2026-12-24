package envs

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// ContextualBandit is a bandit with a linear reward: every episode shows a
// context x drawn uniformly from [-1, 1]^d, the agent picks an action k, and
// the reward is w[k]·x plus Gaussian noise with standard deviation noise. The
// best action for a context is the one with the highest w[k]·x, so it is known.
// Every episode is one step.
//
// The default reward is the drawn value (Outcome["draw"]); Outcome["expected"]
// holds w[k]·x without noise.
type ContextualBandit struct {
	weights  [][]float64
	noise    float64
	r        reward.Reward
	rng      *rand.Rand
	context  []float64
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Discrete
}

// NewContextualBandit returns a contextual bandit with one weight vector per
// action. All weight vectors must have the same non-zero length and be finite,
// and noise must be finite and not negative. r is the reward, or nil for the
// drawn value.
func NewContextualBandit(weights [][]float64, noise float64, r reward.Reward) (*ContextualBandit, error) {
	if len(weights) == 0 {
		return nil, errors.New("envs: a contextual bandit needs at least one action; pass one weight vector per action")
	}
	d := len(weights[0])
	if d == 0 {
		return nil, errors.New("envs: a contextual bandit needs at least one feature; the weight vectors must not be empty")
	}
	copied := make([][]float64, len(weights))
	for k, w := range weights {
		if len(w) != d {
			return nil, fmt.Errorf("envs: action %d has %d weights, action 0 has %d; every action needs the same number of weights", k, len(w), d)
		}
		for i, v := range w {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("envs: weight %d of action %d is not finite; use finite weights", i, k)
			}
		}
		copied[k] = append([]float64(nil), w...)
	}
	if math.IsNaN(noise) || math.IsInf(noise, 0) || noise < 0 {
		return nil, fmt.Errorf("envs: noise must be finite and not negative, got %v; 0 gives a noise-free reward", noise)
	}

	low, high := make([]float64, d), make([]float64, d)
	for i := range low {
		low[i], high[i] = -1, 1
	}
	obs, err := space.NewBox(low, high)
	if err != nil {
		return nil, err
	}
	act, err := space.NewDiscrete(len(weights))
	if err != nil {
		return nil, err
	}
	return &ContextualBandit{
		weights:  copied,
		noise:    noise,
		r:        orDefault(r, drawReward),
		obsSpace: obs,
		actSpace: act,
	}, nil
}

// ObservationSpace returns the box [-1, 1]^d of contexts.
func (c *ContextualBandit) ObservationSpace() space.Space { return c.obsSpace }

// ActionSpace returns Discrete(number of actions).
func (c *ContextualBandit) ActionSpace() space.Space { return c.actSpace }

// Reset draws a new context and returns it as the observation.
func (c *ContextualBandit) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	c.rng = rng
	c.context = make([]float64, len(c.weights[0]))
	for i := range c.context {
		c.context[i] = rng.Float64()*2 - 1
	}
	c.ready = true
	c.finished = false
	return append([]float64(nil), c.context...), nil
}

// Step plays action for the current context and draws its reward.
func (c *ContextualBandit) Step(action []float64) (env.Step, error) {
	if !c.ready {
		return env.Step{}, env.ErrNotReset
	}
	if c.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !c.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}

	expected := dot(c.weights[int(action[0])], c.context)
	draw := expected + c.noise*c.rng.NormFloat64()
	c.finished = true

	r := c.r.Score(reward.Context{
		State:     c.context,
		Action:    action,
		NextState: c.context,
		Done:      true,
		Outcome:   map[string]float64{"draw": draw, "expected": expected},
	})
	return env.Step{
		Observation: append([]float64(nil), c.context...),
		Reward:      r,
		Terminated:  true,
	}, nil
}

// BestAction returns the action with the highest expected reward for the
// context x. Ties go to the lowest index. It returns an error if x is not a
// context of this bandit.
func (c *ContextualBandit) BestAction(x []float64) (int, error) {
	if !c.obsSpace.Contains(x) {
		return 0, fmt.Errorf("%w: context %v", space.ErrNotInSpace, x)
	}
	best, bestValue := 0, math.Inf(-1)
	for k, w := range c.weights {
		if v := dot(w, x); v > bestValue {
			best, bestValue = k, v
		}
	}
	return best, nil
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
