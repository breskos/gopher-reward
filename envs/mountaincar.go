package envs

import (
	"math"
	"math/rand/v2"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Mountain car constants of the continuous version (Gym MountainCarContinuous-v0).
const (
	mcMinPos   = -1.2
	mcMaxPos   = 0.6
	mcMaxSpeed = 0.07
	mcGoalPos  = 0.45
	mcPower    = 0.0015
	mcMaxSteps = 999
)

// MountainCar is the continuous mountain car: an under-powered car must reach
// the flag on the right by swinging back and forth. The observation is
// (position, velocity), the action is the engine force in [−1, 1]; the episode
// terminates at the flag and is truncated after 999 steps.
//
// The default reward is −0.1·u² for every step and +100 for reaching the flag.
// It is a continuous-action test with a sparse goal: a policy that only applies
// force cannot reach the flag, one that builds momentum does.
type MountainCar struct {
	r        reward.Reward
	rng      *rand.Rand
	pos, vel float64
	steps    int
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Box
}

// NewMountainCar returns a mountain car with reward r, or the default reward if
// r is nil.
func NewMountainCar(r reward.Reward) (*MountainCar, error) {
	obs, err := space.NewBox([]float64{mcMinPos, -mcMaxSpeed}, []float64{mcMaxPos, mcMaxSpeed})
	must.OK(err) // the bounds are constants
	act, err := space.NewBox([]float64{-1}, []float64{1})
	must.OK(err) // the bounds are constants
	return &MountainCar{
		r:        orDefault(r, reward.Func(mountainCarReward)),
		obsSpace: obs,
		actSpace: act,
	}, nil
}

// mountainCarReward is −0.1·u² and +100 when the next state is at the flag.
// Its state is the observation before the step.
func mountainCarReward(c reward.Context) float64 {
	u := math.Max(-1, math.Min(1, c.Action[0]))
	r := -0.1 * u * u
	if c.NextState[0] >= mcGoalPos {
		r += 100
	}
	return r
}

// ObservationSpace returns the box of (position, velocity).
func (m *MountainCar) ObservationSpace() space.Space { return m.obsSpace }

// ActionSpace returns the box [−1, 1] of engine forces.
func (m *MountainCar) ActionSpace() space.Space { return m.actSpace }

// Reset starts an episode at a position drawn uniformly from [−0.6, −0.4] with
// zero velocity.
func (m *MountainCar) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	m.rng = rng
	m.pos = -0.6 + 0.2*rng.Float64()
	m.vel = 0
	m.steps = 0
	m.ready = true
	m.finished = false
	return m.observe(), nil
}

// Step applies an engine force for one time step.
func (m *MountainCar) Step(action []float64) (env.Step, error) {
	if !m.ready {
		return env.Step{}, env.ErrNotReset
	}
	if m.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !m.actSpace.Contains(action) {
		return env.Step{}, env.ErrInvalidAction
	}
	prev := m.observe()
	u := action[0]
	m.vel += u*mcPower - 0.0025*math.Cos(3*m.pos)
	m.vel = math.Max(-mcMaxSpeed, math.Min(mcMaxSpeed, m.vel))
	m.pos += m.vel
	m.pos = math.Max(mcMinPos, math.Min(mcMaxPos, m.pos))
	if m.pos == mcMinPos && m.vel < 0 {
		m.vel = 0
	}
	m.steps++

	terminated := m.pos >= mcGoalPos
	truncated := !terminated && m.steps >= mcMaxSteps
	m.finished = terminated || truncated

	obs := m.observe()
	r := m.r.Score(reward.Context{
		State:     prev,
		Action:    action,
		NextState: obs,
		Done:      m.finished,
	})
	return env.Step{Observation: obs, Reward: r, Terminated: terminated, Truncated: truncated}, nil
}

func (m *MountainCar) observe() []float64 {
	return []float64{m.pos, m.vel}
}
