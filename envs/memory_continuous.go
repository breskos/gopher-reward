package envs

import (
	"errors"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// DelayedTarget is the memory task with continuous actions. At the first step a
// cue c, −1 or +1, is shown; the observation is blank for delay steps; at the
// decision step the agent must answer with a number in [−1, 1] that matches the
// cue. The observation is (cue, decision), as in DelayedCue: the cue is visible
// only on the first step, and decision is 1 only on the decision step. The
// episode has delay+1 steps and ends at the decision.
//
// The reward is zero before the decision and −(a − c)² at it: the best answer
// scores 0, and always answering 0 scores −1. A policy that sees only the current
// observation cannot know the cue at the decision; a recurrent one can.
type DelayedTarget struct {
	delay    int
	cue      float64
	steps    int
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Box
}

var errTargetDelay = errors.New("envs: DelayedTarget needs a delay of at least 1; the target is shown that many steps before it must be matched")

// NewDelayedTarget returns the continuous memory task with the given delay, at
// least 1.
func NewDelayedTarget(delay int) (*DelayedTarget, error) {
	if delay < 1 {
		return nil, errTargetDelay
	}
	obs, err := space.NewBox([]float64{-1, 0}, []float64{1, 1})
	must.OK(err) // the bounds are constants
	act, err := space.NewBox([]float64{-1}, []float64{1})
	must.OK(err) // the bounds are constants
	return &DelayedTarget{delay: delay, obsSpace: obs, actSpace: act}, nil
}

// ObservationSpace returns the box of (cue, decision).
func (d *DelayedTarget) ObservationSpace() space.Space { return d.obsSpace }

// ActionSpace returns the box [−1, 1] of the answers.
func (d *DelayedTarget) ActionSpace() space.Space { return d.actSpace }

// Reset shows a new cue, −1 or +1 with equal probability, at the first step.
func (d *DelayedTarget) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	d.cue = 1
	if rng.IntN(2) == 0 {
		d.cue = -1
	}
	d.steps = 0
	d.ready = true
	d.finished = false
	return []float64{d.cue, 0}, nil
}

// Step takes one time step. Actions before the decision are ignored; the action
// at the decision answers the cue and ends the episode.
func (d *DelayedTarget) Step(action []float64) (env.Step, error) {
	if !d.ready {
		return env.Step{}, env.ErrNotReset
	}
	if d.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !d.actSpace.Contains(action) {
		return env.Step{}, env.ErrInvalidAction
	}
	decide := d.steps == d.delay
	d.steps++
	if decide {
		d.finished = true
		diff := action[0] - d.cue
		return env.Step{Observation: []float64{0, 0}, Reward: -diff * diff, Terminated: true}, nil
	}
	obs := []float64{0, 0}
	if d.steps == d.delay {
		obs = []float64{0, 1} // the next state is the decision state
	}
	return env.Step{Observation: obs}, nil
}
