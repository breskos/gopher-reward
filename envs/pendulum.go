package envs

import (
	"fmt"
	"math"
	"math/rand/v2"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Pendulum constants of the classic control problem (Gym Pendulum-v1).
const (
	pendGravity   = 10.0
	pendMass      = 1.0
	pendLength    = 1.0
	pendDt        = 0.05
	pendMaxSpeed  = 8.0
	pendMaxTorque = 2.0
	pendMaxSteps  = 200
)

// Pendulum is the swing-up problem: a rod that starts at a random angle must be
// held upright by a torque in [−2, 2]. The observation is (cos θ, sin θ, θ̇),
// the action is the torque, and the episode is truncated after 200 steps. It is
// never terminated.
//
// The default reward is the Gym cost, negated: −(θ² + 0.1·θ̇² + 0.001·u²) with θ
// normalized to [−π, π). It is a continuous-action test with a known optimum:
// keep the rod upright with a small torque.
type Pendulum struct {
	r        reward.Reward
	rng      *rand.Rand
	theta    float64
	thetaDot float64
	steps    int
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Box
}

// NewPendulum returns a pendulum with reward r, or the default reward if r is nil.
func NewPendulum(r reward.Reward) (*Pendulum, error) {
	obs, err := space.NewBox(
		[]float64{-1, -1, -pendMaxSpeed},
		[]float64{1, 1, pendMaxSpeed},
	)
	must.OK(err) // the bounds are constants
	act, err := space.NewBox([]float64{-pendMaxTorque}, []float64{pendMaxTorque})
	must.OK(err) // the bounds are constants
	return &Pendulum{
		r:        orDefault(r, reward.Func(pendulumReward)),
		obsSpace: obs,
		actSpace: act,
	}, nil
}

// pendulumReward is the Gym cost, negated. Its state is the observation before the step.
func pendulumReward(c reward.Context) float64 {
	theta := math.Atan2(c.State[1], c.State[0])
	thetaDot := c.State[2]
	u := math.Max(-pendMaxTorque, math.Min(pendMaxTorque, c.Action[0]))
	return -(normalizeAngle(theta)*normalizeAngle(theta) + 0.1*thetaDot*thetaDot + 0.001*u*u)
}

// normalizeAngle maps an angle to [−π, π). math.Mod keeps the sign of its
// argument, so the wrap is done with floor.
func normalizeAngle(x float64) float64 {
	return x - 2*math.Pi*math.Floor((x+math.Pi)/(2*math.Pi))
}

// ObservationSpace returns the box of (cos θ, sin θ, θ̇).
func (p *Pendulum) ObservationSpace() space.Space { return p.obsSpace }

// ActionSpace returns the box [−2, 2] of torques.
func (p *Pendulum) ActionSpace() space.Space { return p.actSpace }

// Reset starts an episode at an angle drawn uniformly from [−π, π) with a
// velocity drawn uniformly from [−1, 1].
func (p *Pendulum) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	p.rng = rng
	p.theta = rng.Float64()*2*math.Pi - math.Pi
	p.thetaDot = rng.Float64()*2 - 1
	p.steps = 0
	p.ready = true
	p.finished = false
	return p.observe(), nil
}

// Step applies a torque for one time step.
func (p *Pendulum) Step(action []float64) (env.Step, error) {
	if !p.ready {
		return env.Step{}, env.ErrNotReset
	}
	if p.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !p.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}
	prev := p.observe()
	u := math.Max(-pendMaxTorque, math.Min(pendMaxTorque, action[0]))
	p.thetaDot += (3*pendGravity/(2*pendLength)*math.Sin(p.theta) + 3/(pendMass*pendLength*pendLength)*u) * pendDt
	p.thetaDot = math.Max(-pendMaxSpeed, math.Min(pendMaxSpeed, p.thetaDot))
	p.theta += p.thetaDot * pendDt
	p.steps++
	truncated := p.steps >= pendMaxSteps
	p.finished = truncated

	obs := p.observe()
	r := p.r.Score(reward.Context{
		State:     prev,
		Action:    action,
		NextState: obs,
		Done:      p.finished,
	})
	return env.Step{Observation: obs, Reward: r, Truncated: truncated}, nil
}

func (p *Pendulum) observe() []float64 {
	return []float64{math.Cos(p.theta), math.Sin(p.theta), p.thetaDot}
}
