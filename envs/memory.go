package envs

import (
	"errors"
	"math/rand/v2"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// DelayedCue is a memory task. At the first step a cue, 0 or 1, is shown; then
// the observation is blank for delay steps; at the decision step the agent must
// answer the cue. Its observation is (cue, decision): the cue is visible only
// on the first step, and decision is 1 only on the decision step. The episode
// has delay+1 steps and ends at the decision.
//
// The default reward is 1 for answering the cue and 0 otherwise. A policy that
// sees only the current observation is right half the time; one that remembers
// the cue for delay steps is always right. With stacked observations it needs a
// stack of at least delay+1 observations. It is the test of memory.
type DelayedCue struct {
	r        reward.Reward
	delay    int
	rng      *rand.Rand
	cue      int
	steps    int
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Discrete
}

var errDelay = errors.New("envs: DelayedCue needs a delay of at least 1; the cue is shown that many steps before the choice")

// NewDelayedCue returns the memory task with the given delay, at least 1. r is
// the reward, or nil for the default.
func NewDelayedCue(delay int, r reward.Reward) (*DelayedCue, error) {
	if delay < 1 {
		return nil, errDelay
	}
	obs, err := space.NewBox([]float64{-1, 0}, []float64{1, 1})
	must.OK(err) // the bounds are constants
	act, err := space.NewDiscrete(2)
	must.OK(err) // the bounds are constants
	return &DelayedCue{r: orDefault(r, reward.Func(delayedCueReward)), delay: delay, obsSpace: obs, actSpace: act}, nil
}

// delayedCueReward is 1 when the answer equals the cue. The environment reports
// the match in Outcome, since the cue is not part of the observation at the
// decision.
func delayedCueReward(c reward.Context) float64 {
	if c.Outcome != nil && c.Outcome["correct"] == 1 {
		return 1
	}
	return 0
}

// ObservationSpace returns the box of (cue, decision).
func (d *DelayedCue) ObservationSpace() space.Space { return d.obsSpace }

// ActionSpace returns the two answers.
func (d *DelayedCue) ActionSpace() space.Space { return d.actSpace }

// Reset shows a new cue, drawn uniformly, at the first step.
func (d *DelayedCue) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	d.rng = rng
	d.cue = rng.IntN(2)
	d.steps = 0
	d.ready = true
	d.finished = false
	return []float64{float64(2*d.cue - 1), 0}, nil
}

// Step takes one time step. Actions before the decision are ignored; the action
// taken in the decision state answers the cue and ends the episode.
func (d *DelayedCue) Step(action []float64) (env.Step, error) {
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
	outcome := map[string]float64{}
	if decide {
		d.finished = true
		if int(action[0]) == d.cue {
			outcome["correct"] = 1
		}
		obs := []float64{0, 0}
		r := d.r.Score(reward.Context{State: []float64{0, 1}, Action: action, NextState: obs, Done: true, Outcome: outcome})
		return env.Step{Observation: obs, Reward: r, Terminated: true}, nil
	}
	obs := []float64{0, 0}
	if d.steps == d.delay {
		obs = []float64{0, 1} // the next state is the decision state
	}
	r := d.r.Score(reward.Context{State: []float64{0, 0}, Action: action, NextState: obs, Outcome: outcome})
	return env.Step{Observation: obs, Reward: r}, nil
}
