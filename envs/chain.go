package envs

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// Chain is a row of n states, 0 to n-1, that starts in state 0. Action 0 moves
// one state to the left (staying at 0), action 1 one state to the right. The
// episode terminates in the goal state n-1 and is truncated after 4n steps.
//
// The default reward is delayed: 1 for the step that reaches the goal, 0
// otherwise. Its best policy always moves right and reaches the goal in n-1
// steps. Shaping with the distance to the goal makes the signal immediate
// without changing the best policy.
type Chain struct {
	n        int
	r        reward.Reward
	state    int
	steps    int
	ready    bool
	finished bool
	obsSpace space.Discrete
	actSpace space.Discrete
}

// NewChain returns a chain of n states, n at least 2. r is the reward, or nil
// for the default delayed reward.
func NewChain(n int, r reward.Reward) (*Chain, error) {
	if n < 2 {
		return nil, fmt.Errorf("envs: a chain needs at least 2 states, got %d; the goal is the last state, so 1 would start at the goal", n)
	}
	obs, err := space.NewDiscrete(n)
	if err != nil {
		return nil, err
	}
	act, err := space.NewDiscrete(2)
	if err != nil {
		return nil, err
	}
	goal := float64(n - 1)
	def := reward.Func(func(c reward.Context) float64 {
		if c.NextState[0] == goal {
			return 1
		}
		return 0
	})
	return &Chain{n: n, r: orDefault(r, def), obsSpace: obs, actSpace: act}, nil
}

// Goal returns the index of the goal state, n-1.
func (c *Chain) Goal() int { return c.n - 1 }

// ObservationSpace returns Discrete(n): the index of the state.
func (c *Chain) ObservationSpace() space.Space { return c.obsSpace }

// ActionSpace returns Discrete(2): 0 left, 1 right.
func (c *Chain) ActionSpace() space.Space { return c.actSpace }

// Reset starts an episode in state 0.
func (c *Chain) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	c.state = 0
	c.steps = 0
	c.ready = true
	c.finished = false
	return []float64{0}, nil
}

// Step moves left or right and returns the reward of the step.
func (c *Chain) Step(action []float64) (env.Step, error) {
	if !c.ready {
		return env.Step{}, env.ErrNotReset
	}
	if c.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !c.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}

	prev := c.state
	if action[0] == 1 {
		c.state = min(c.state+1, c.n-1)
	} else {
		c.state = max(c.state-1, 0)
	}
	c.steps++
	terminated := c.state == c.n-1
	truncated := !terminated && c.steps >= 4*c.n
	c.finished = terminated || truncated

	r := c.r.Score(reward.Context{
		State:     []float64{float64(prev)},
		Action:    action,
		NextState: []float64{float64(c.state)},
		Done:      c.finished,
	})
	return env.Step{
		Observation: []float64{float64(c.state)},
		Reward:      r,
		Terminated:  terminated,
		Truncated:   truncated,
	}, nil
}
