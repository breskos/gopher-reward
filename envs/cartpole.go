package envs

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Cart-pole constants of the classic control problem (Barto, Sutton and
// Anderson, 1983), as in OpenAI Gym.
const (
	cpGravity        = 9.8
	cpMassCart       = 1.0
	cpMassPole       = 0.1
	cpTotalMass      = cpMassCart + cpMassPole
	cpHalfLength     = 0.5
	cpPoleMassLength = cpMassPole * cpHalfLength
	cpForce          = 10.0
	cpTau            = 0.02
	cpThetaLimit     = 12 * math.Pi / 180
	cpXLimit         = 2.4
	cpMaxSteps       = 500
)

// CartPole is the balancing problem of a pole on a cart. The observation is
// (position, velocity, angle, angular velocity) of the pole, the actions are 0
// (push left) and 1 (push right). An episode terminates when the pole falls
// more than 12 degrees or the cart leaves the track at ±2.4, and is truncated
// after 500 steps. The default reward is 1 per step.
//
// A policy that pushes towards the side the pole leans to balances it for the
// full 500 steps, which makes the problem a test with a known best policy.
type CartPole struct {
	r        reward.Reward
	rng      *rand.Rand
	state    [4]float64
	steps    int
	ready    bool
	finished bool
	obsSpace space.Box
	actSpace space.Discrete
}

// NewCartPole returns a cart-pole environment with reward r, or the default
// reward if r is nil.
func NewCartPole(r reward.Reward) (*CartPole, error) {
	obs, err := space.NewBox(
		[]float64{-2 * cpXLimit, -1e3, -2 * cpThetaLimit, -1e3},
		[]float64{2 * cpXLimit, 1e3, 2 * cpThetaLimit, 1e3},
	)
	must.OK(err) // the bounds are constants
	act, err := space.NewDiscrete(2)
	must.OK(err) // the bounds are constants
	return &CartPole{
		r:        orDefault(r, reward.Func(func(reward.Context) float64 { return 1 })),
		obsSpace: obs,
		actSpace: act,
	}, nil
}

// ObservationSpace returns the box of (position, velocity, angle, angular
// velocity). The bounds are nominal: a step may leave them slightly.
func (c *CartPole) ObservationSpace() space.Space { return c.obsSpace }

// ActionSpace returns Discrete(2).
func (c *CartPole) ActionSpace() space.Space { return c.actSpace }

// Reset starts an episode from a state drawn uniformly from ±0.05 per element.
func (c *CartPole) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	c.rng = rng
	for i := range c.state {
		c.state[i] = rng.Float64()*0.1 - 0.05
	}
	c.steps = 0
	c.ready = true
	c.finished = false
	return c.observe(), nil
}

// Step applies an action and integrates the dynamics for one time step.
func (c *CartPole) Step(action []float64) (env.Step, error) {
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
	force := cpForce
	if action[0] == 0 {
		force = -cpForce
	}
	x, xDot, theta, thetaDot := prev[0], prev[1], prev[2], prev[3]
	cos, sin := math.Cos(theta), math.Sin(theta)
	temp := (force + cpPoleMassLength*thetaDot*thetaDot*sin) / cpTotalMass
	thetaAcc := (cpGravity*sin - cos*temp) /
		(cpHalfLength * (4.0/3.0 - cpMassPole*cos*cos/cpTotalMass))
	xAcc := temp - cpPoleMassLength*thetaAcc*cos/cpTotalMass

	c.state = [4]float64{
		x + cpTau*xDot,
		xDot + cpTau*xAcc,
		theta + cpTau*thetaDot,
		thetaDot + cpTau*thetaAcc,
	}
	c.steps++

	terminated := math.Abs(c.state[0]) > cpXLimit || math.Abs(c.state[2]) > cpThetaLimit
	truncated := !terminated && c.steps >= cpMaxSteps
	c.finished = terminated || truncated

	r := c.r.Score(reward.Context{
		State:     prev[:],
		Action:    action,
		NextState: c.state[:],
		Done:      c.finished,
	})
	return env.Step{
		Observation: c.observe(),
		Reward:      r,
		Terminated:  terminated,
		Truncated:   truncated,
	}, nil
}

func (c *CartPole) observe() []float64 {
	return append([]float64(nil), c.state[:]...)
}
