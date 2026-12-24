package env

import (
	"errors"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

var (
	// ErrNotReset is returned by Step before the first Reset.
	ErrNotReset = errors.New("env: Step called before Reset; call Reset first to get the first observation")
	// ErrEpisodeOver is returned by Step after an episode ended, until Reset is called.
	ErrEpisodeOver = errors.New("env: the episode is over; call Reset to start a new one")
	// ErrInvalidAction is returned by Step for an action outside the action space.
	ErrInvalidAction = errors.New("env: action is not in the action space; check its size, its bounds for a Box or its range for a Discrete")
	// ErrNilRand is returned by Reset when no random source is given.
	ErrNilRand = errors.New("env: Reset needs a random source; pass a seeded *rand.Rand so episodes are reproducible")
)

// Env is an environment an agent acts in.
type Env interface {
	// ObservationSpace describes the observations Reset and Step return.
	ObservationSpace() space.Space
	// ActionSpace describes the actions Step accepts.
	ActionSpace() space.Space
	// Reset starts a new episode and returns its first observation. All
	// randomness of the episode is drawn from rng, so the same seed gives the
	// same episodes.
	Reset(rng *rand.Rand) ([]float64, error)
	// Step applies action and returns the outcome of the step.
	Step(action []float64) (Step, error)
}

// Step is the outcome of one call to Env.Step.
type Step struct {
	// Observation is the observation after the step.
	Observation []float64
	// Reward is the reward of the step, as computed by the environment's Reward.
	Reward float64
	// Terminated reports that the episode ended on its own terms: the goal was
	// reached or the system failed.
	Terminated bool
	// Truncated reports that the episode was cut short by a limit, such as a
	// time limit. The episode is not over in the sense of the task.
	Truncated bool
}

// Done reports whether the episode ended, either Terminated or Truncated.
func (s Step) Done() bool {
	return s.Terminated || s.Truncated
}
