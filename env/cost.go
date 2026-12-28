package env

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

// CostReporter is implemented by environments that report a cost per step next
// to the reward. The cost is a second signal the policy must keep within a limit
// (see the constrained training of package pg); it does not change the reward.
type CostReporter interface {
	// LastCost returns the cost of the last step; zero after a reset.
	LastCost() float64
}

// CostsReporter is implemented by environments that report several costs per
// step, each with its own limit (see pg.Config.Constraints and
// sac.Config.Constraints). WithCosts makes one; WithCost and WithActionCost
// report one cost this way too.
type CostsReporter interface {
	// Costs returns the number of costs of every step.
	Costs() int
	// LastCosts returns the costs of the last step, Costs of them; zeros after
	// a reset. The slice is the caller's.
	LastCosts() []float64
}

// WithCost wraps e so that every step reports a cost, computed by cost from the
// observation the step reached. Cost must return a finite value; a non-finite
// value makes the step fail. The reward and the episode are those of e.
func WithCost(e Env, cost func(obs []float64) float64) (Env, error) {
	if e == nil {
		return nil, errors.New("env: WithCost needs an environment; pass the one to attach the cost to")
	}
	if cost == nil {
		return nil, errors.New("env: WithCost needs a cost function; it maps an observation to the cost of reaching it")
	}
	return &costEnv{inner: e, cost: func(_, obs []float64) float64 { return cost(obs) }}, nil
}

// WithActionCost is WithCost for a cost that depends on the action too, such as
// the energy a step uses: cost receives the action and the observation the step
// reached. The action is the one passed to Step, before the environment clips
// it, so a cost on its size sees what the policy asked for.
func WithActionCost(e Env, cost func(action, obs []float64) float64) (Env, error) {
	if e == nil {
		return nil, errors.New("env: WithActionCost needs an environment; pass the one to attach the cost to")
	}
	if cost == nil {
		return nil, errors.New("env: WithActionCost needs a cost function; it maps an action and the observation it reached to a cost")
	}
	return &costEnv{inner: e, cost: cost}, nil
}

// WithCosts wraps e so that every step reports n costs, computed by cost from
// the action (as passed to Step) and the observation the step reached. Cost must
// return n finite values; anything else makes the step fail. The reward and the
// episode are those of e. LastCost reports the first cost.
func WithCosts(e Env, n int, cost func(action, obs []float64) []float64) (Env, error) {
	if e == nil {
		return nil, errors.New("env: WithCosts needs an environment; pass the one to attach the costs to")
	}
	if n < 1 {
		return nil, fmt.Errorf("env: WithCosts needs at least one cost, got %d", n)
	}
	if cost == nil {
		return nil, errors.New("env: WithCosts needs a cost function; it maps an action and the observation it reached to the costs")
	}
	return &costEnv{inner: e, costs: cost, n: n, lasts: make([]float64, n)}, nil
}

type costEnv struct {
	inner Env
	cost  func(action, obs []float64) float64   // one cost (WithCost, WithActionCost)
	costs func(action, obs []float64) []float64 // n costs (WithCosts)
	n     int                                   // number of costs with costs; zero otherwise
	last  float64
	lasts []float64 // the costs of the last step with costs
}

func (c *costEnv) ObservationSpace() space.Space { return c.inner.ObservationSpace() }
func (c *costEnv) ActionSpace() space.Space      { return c.inner.ActionSpace() }

// LastCost returns the cost of the last step: the first one of several.
func (c *costEnv) LastCost() float64 { return c.last }

// Costs returns the number of costs per step.
func (c *costEnv) Costs() int { return max(1, c.n) }

// LastCosts returns the costs of the last step.
func (c *costEnv) LastCosts() []float64 {
	if c.n == 0 {
		return []float64{c.last}
	}
	return append([]float64(nil), c.lasts...)
}

func (c *costEnv) Reset(rng *rand.Rand) ([]float64, error) {
	c.last = 0
	clear(c.lasts)
	return c.inner.Reset(rng)
}

func (c *costEnv) Step(action []float64) (Step, error) {
	s, err := c.inner.Step(action)
	if err != nil {
		return s, err
	}
	if c.n > 0 {
		vs := c.costs(action, s.Observation)
		if len(vs) != c.n {
			return Step{}, fmt.Errorf("env: the cost function returned %d costs, want %d", len(vs), c.n)
		}
		for _, v := range vs {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return Step{}, fmt.Errorf("env: cost %v is not finite; the cost function must return finite values", v)
			}
		}
		copy(c.lasts, vs)
		c.last = vs[0]
		return s, nil
	}
	v := c.cost(action, s.Observation)
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return Step{}, fmt.Errorf("env: cost %v is not finite; the cost function must return finite values", v)
	}
	c.last = v
	return s, nil
}

// costState is the saved state of a cost wrapper.
type costState struct {
	Last  float64   `json:"last"`
	Lasts []float64 `json:"lasts,omitempty"`
	Inner []byte    `json:"inner"`
}

// Snapshot saves the last cost and the state of the wrapped environment. It
// fails with an error that wraps ErrUnsupported when the inner environment has no
// snapshot.
func (c *costEnv) Snapshot() ([]byte, error) {
	inner, err := SnapshotOf(c.inner)
	if err != nil {
		return nil, err
	}
	return json.Marshal(costState{Last: c.last, Lasts: c.lasts, Inner: inner})
}

// Restore reads the state written by Snapshot.
func (c *costEnv) Restore(data []byte) error {
	var s costState
	if err := json.Unmarshal(data, &s); err != nil {
		return fmt.Errorf("env: cost state: %w", err)
	}
	if len(s.Lasts) != c.n && (c.n > 0 || len(s.Lasts) > 0) {
		return fmt.Errorf("env: cost state holds %d costs, the wrapper reports %d", len(s.Lasts), c.n)
	}
	if err := RestoreOf(c.inner, s.Inner); err != nil {
		return err
	}
	c.last = s.Last
	copy(c.lasts, s.Lasts)
	return nil
}
