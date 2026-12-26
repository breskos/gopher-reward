package envs

import (
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Dials is a small environment with a multi-discrete action: two dials, each with
// three settings. Each step a target setting for both dials is drawn; the
// observation shows the target as one-hot vectors, and the reward is half a point
// for each dial set to its target. An episode has ten steps, so the best return is
// 10. The task is a contextual bandit with nine contexts, meant for the structured
// spaces (branching DQN and the policy gradient on multi-discrete actions).
type Dials struct {
	rng      *rand.Rand
	target   [2]int
	steps    int
	ready    bool
	obsSpace space.Space
	actSpace space.MultiDiscrete
}

// DialsSettings is the number of settings of each dial.
const (
	DialsSettings = 3
	dialsHorizon  = 10
)

// NewDials returns a dials environment with a flat observation of six values.
func NewDials() (*Dials, error) {
	act, err := space.NewMultiDiscrete(DialsSettings, DialsSettings)
	must.OK(err) // the bounds are constants
	obs, err := space.NewBox(zeros(2*DialsSettings), ones(2*DialsSettings))
	must.OK(err) // the bounds are constants
	return &Dials{obsSpace: obs, actSpace: act}, nil
}

// NewDialsDict is the same task with the observation described as a dictionary of
// the two dials' one-hot vectors. The values are the same as NewDials gives, in
// the same order, so an algorithm sees the same numbers.
func NewDialsDict() (*Dials, error) {
	d, err := NewDials()
	if err != nil {
		return nil, err
	}
	first, err := space.NewBox(zeros(DialsSettings), ones(DialsSettings))
	must.OK(err) // the bounds are constants
	second, err := space.NewBox(zeros(DialsSettings), ones(DialsSettings))
	must.OK(err) // the bounds are constants
	dict, err := space.NewDict(space.Named{Name: "first", Space: first}, space.Named{Name: "second", Space: second})
	must.OK(err) // the bounds are constants
	d.obsSpace = dict
	return d, nil
}

// ObservationSpace describes the observation.
func (d *Dials) ObservationSpace() space.Space { return d.obsSpace }

// ActionSpace describes the two dials.
func (d *Dials) ActionSpace() space.Space { return d.actSpace }

// Reset starts an episode with a new target drawn from rng.
func (d *Dials) Reset(rng *rand.Rand) ([]float64, error) {
	d.rng = rng
	d.steps = 0
	d.ready = true
	d.draw()
	return d.observation(), nil
}

// Step scores the action against the target and draws the next target.
func (d *Dials) Step(action []float64) (env.Step, error) {
	if !d.ready {
		return env.Step{}, errors.New("envs: Dials.Step called before Reset; call Reset first")
	}
	if len(action) != 2 {
		return env.Step{}, fmt.Errorf("envs: Dials needs 2 actions, got %d", len(action))
	}
	reward := 0.0
	for k := range 2 {
		v := action[k]
		if v != float64(int(v)) || v < 0 || v >= DialsSettings {
			return env.Step{}, fmt.Errorf("envs: dial %d setting %v is not in 0 to %d", k, v, DialsSettings-1)
		}
		if int(v) == d.target[k] {
			reward += 0.5
		}
	}
	d.steps++
	d.draw()
	return env.Step{
		Observation: d.observation(),
		Reward:      reward,
		Truncated:   d.steps >= dialsHorizon,
	}, nil
}

func (d *Dials) draw() {
	d.target[0] = d.rng.IntN(DialsSettings)
	d.target[1] = d.rng.IntN(DialsSettings)
}

func (d *Dials) observation() []float64 {
	o := make([]float64, 2*DialsSettings)
	o[d.target[0]] = 1
	o[DialsSettings+d.target[1]] = 1
	return o
}

func zeros(n int) []float64 { return make([]float64, n) }

func ones(n int) []float64 {
	o := make([]float64, n)
	for i := range o {
		o[i] = 1
	}
	return o
}
