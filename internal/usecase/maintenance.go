package usecase

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// Maintenance is a machine whose wear grows from 0 to Max. Each period it
// either runs (action 0) or is serviced (action 1). Running earns Profit minus
// Wear per wear level, and fails with probability BaseFail + WearFail·(wear/Max)²;
// a failure earns nothing, costs FailCost and leaves the machine as good as new.
// Otherwise the wear rises by one with probability WearUp, capped at Max. A
// service costs ServiceCost, earns nothing, and resets the wear to zero without
// failure risk in that period.
type Maintenance struct {
	Max         int
	Profit      float64
	Wear        float64
	BaseFail    float64
	WearFail    float64
	WearUp      float64
	FailCost    float64
	ServiceCost float64
	Gamma       float64
}

// DefaultMaintenance is the use case of gopher-reward-data.
func DefaultMaintenance() Maintenance {
	return Maintenance{Max: 10, Profit: 2, Wear: 0.15, BaseFail: 0.02, WearFail: 0.1, WearUp: 0.6,
		FailCost: 30, ServiceCost: 4, Gamma: 0.95}
}

// failProb returns the probability that a running machine fails at wear w.
func (m Maintenance) failProb(w int) float64 {
	x := float64(w) / float64(m.Max)
	return m.BaseFail + m.WearFail*x*x
}

// Model is the exact dynamics for Solve and EvaluatePolicy.
func (m Maintenance) Model() Model {
	return func(w, a int) (float64, []Outcome) {
		if a == 1 {
			return -m.ServiceCost, []Outcome{{Next: 0, Prob: 1}}
		}
		pf := m.failProb(w)
		up := min(w+1, m.Max)
		prod := m.Profit - m.Wear*float64(w)
		reward := pf*(-m.FailCost) + (1-pf)*prod
		outs := []Outcome{{Next: 0, Prob: pf}}
		if up == w {
			outs = append(outs, Outcome{Next: w, Prob: 1 - pf})
		} else {
			outs = append(outs, Outcome{Next: up, Prob: (1 - pf) * m.WearUp}, Outcome{Next: w, Prob: (1 - pf) * (1 - m.WearUp)})
		}
		return reward, outs
	}
}

// Solve returns the optimal values of every wear level and an optimal action.
func (m Maintenance) Solve() ([]float64, []int, error) {
	return Solve(m.Max+1, 2, m.Model(), m.Gamma)
}

// Threshold returns the policy that services the machine once the wear reaches k.
func (m Maintenance) Threshold(k int) []int {
	pol := make([]int, m.Max+1)
	for w := range pol {
		if w >= k {
			pol[w] = 1
		}
	}
	return pol
}

// MaintenanceEnv is the use case as an environment. The observation is the wear
// divided by Max, the action is 0 (run) or 1 (service). Episodes are cut short
// after a fixed number of periods by a TimeLimit wrapper.
type MaintenanceEnv struct {
	m    Maintenance
	rng  *rand.Rand
	wear int
}

// NewMaintenanceEnv returns the environment of m.
func NewMaintenanceEnv(m Maintenance) (*MaintenanceEnv, error) {
	if m.Max < 1 || m.WearUp < 0 || m.WearUp > 1 || m.BaseFail < 0 || m.BaseFail+m.WearFail > 1 || m.Gamma <= 0 || m.Gamma >= 1 {
		return nil, fmt.Errorf("usecase: invalid maintenance %+v; Max must be at least 1, WearUp in [0, 1], BaseFail zero or more with BaseFail + WearFail at most 1, and Gamma in (0, 1)", m)
	}
	return &MaintenanceEnv{m: m}, nil
}

// ObservationSpace is the wear fraction in [0, 1].
func (e *MaintenanceEnv) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{0}, []float64{1})
	return b
}

// ActionSpace is run or service.
func (e *MaintenanceEnv) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(2)
	return d
}

// Reset starts a new machine, as good as new.
func (e *MaintenanceEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	e.rng = rng
	e.wear = 0
	return e.obs(), nil
}

// Step runs or services the machine and draws the outcome of the period. The
// reward is that of the drawn outcome, so the environment's rewards are random
// as in a real machine; the outcome is identified by its index in Model, since
// a wear that stays at zero has the same next state as a failure.
func (e *MaintenanceEnv) Step(action []float64) (env.Step, error) {
	if e.rng == nil {
		return env.Step{}, env.ErrNotReset
	}
	if len(action) != 1 || (action[0] != 0 && action[0] != 1) {
		return env.Step{}, fmt.Errorf("%w: action %v, want 0 (run) or 1 (service)", env.ErrInvalidAction, action)
	}
	a := int(action[0])
	_, outs := e.m.Model()(e.wear, a)
	u := e.rng.Float64()
	idx, acc := len(outs)-1, 0.0
	for i, o := range outs {
		acc += o.Prob
		if u < acc {
			idx = i
			break
		}
	}
	var reward float64
	switch {
	case a == 1:
		reward = -e.m.ServiceCost
	case idx == 0:
		reward = -e.m.FailCost
	default:
		reward = e.m.Profit - e.m.Wear*float64(e.wear)
	}
	e.wear = outs[idx].Next
	return env.Step{Observation: e.obs(), Reward: reward}, nil
}

func (e *MaintenanceEnv) obs() []float64 { return []float64{float64(e.wear) / float64(e.m.Max)} }
