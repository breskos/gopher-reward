package envs

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// GoalEnv is an environment whose episodes ask for a goal. The observation holds
// the state and the desired goal; the achieved goal is the part of the state
// that the goal is about. Hindsight experience replay (package her) needs the
// goal to be replaceable in an observation and the reward to be recomputable
// for any goal, which is what the methods below provide.
type GoalEnv interface {
	env.Env
	// AchievedGoal returns the goal that the observation has reached.
	AchievedGoal(obs []float64) []float64
	// DesiredGoal returns the goal that the episode asks for.
	DesiredGoal(obs []float64) []float64
	// WithGoal returns a copy of the observation whose desired goal is goal.
	WithGoal(obs, goal []float64) []float64
	// ComputeReward returns the reward for having reached achieved when desired
	// was asked for. It depends on the two goals only, so the reward of a
	// relabelled transition can be computed from the goal it is relabelled with.
	ComputeReward(achieved, desired []float64) float64
}

const (
	pointGoalStep      = 0.1
	pointGoalTolerance = 0.05
	pointGoalSteps     = 50
)

// PointGoal is a point in the square [−1, 1]² that moves by at most 0.1 per
// step, with a two-dimensional action in [−1, 1]². Each episode draws a goal
// uniformly in the square and asks the point to reach it. The reward is 0
// within 0.05 of the goal and −1 elsewhere. The observation is (x, y, gx, gy).
// An episode lasts 50 steps and is truncated there; reaching the goal does not
// end it.
type PointGoal struct {
	obsSpace  space.Box
	actSpace  space.Box
	pos       []float64
	goal      []float64
	ready     bool
	finished  bool
	stepCount int
}

var _ GoalEnv = (*PointGoal)(nil)

// NewPointGoal returns a point that has to reach its goal.
func NewPointGoal() (*PointGoal, error) {
	// The bounds are constants with low below high, so the boxes cannot fail.
	obs, err := space.NewBox([]float64{-1, -1, -1, -1}, []float64{1, 1, 1, 1})
	must.OK(err)
	act, err := space.NewBox([]float64{-1, -1}, []float64{1, 1})
	must.OK(err)
	return &PointGoal{obsSpace: obs, actSpace: act, pos: make([]float64, 2), goal: make([]float64, 2)}, nil
}

// ObservationSpace returns the box of (x, y, gx, gy).
func (p *PointGoal) ObservationSpace() space.Space { return p.obsSpace }

// ActionSpace returns the box of the two velocity components.
func (p *PointGoal) ActionSpace() space.Space { return p.actSpace }

// Reset places the point and the goal uniformly in the square.
func (p *PointGoal) Reset(rng *rand.Rand) ([]float64, error) {
	for i := range p.pos {
		p.pos[i] = 2*rng.Float64() - 1
		p.goal[i] = 2*rng.Float64() - 1
	}
	p.ready = true
	p.finished = false
	p.stepCount = 0
	return p.observe(), nil
}

// Step moves the point by the action times 0.1, clipped at the edges of the square,
// and returns the reward
// of the new position against the goal.
func (p *PointGoal) Step(action []float64) (env.Step, error) {
	if !p.ready {
		return env.Step{}, env.ErrNotReset
	}
	if p.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !p.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}
	for i := range p.pos {
		p.pos[i] = math.Max(-1, math.Min(1, p.pos[i]+pointGoalStep*action[i]))
	}
	p.stepCount++
	truncated := p.stepCount >= pointGoalSteps
	p.finished = truncated
	return env.Step{
		Observation: p.observe(),
		Reward:      p.ComputeReward(p.pos, p.goal),
		Truncated:   truncated,
	}, nil
}

// AchievedGoal returns the position in the observation.
func (p *PointGoal) AchievedGoal(obs []float64) []float64 { return append([]float64(nil), obs[:2]...) }

// DesiredGoal returns the goal in the observation.
func (p *PointGoal) DesiredGoal(obs []float64) []float64 { return append([]float64(nil), obs[2:4]...) }

// WithGoal returns the observation with its goal replaced.
func (p *PointGoal) WithGoal(obs, goal []float64) []float64 {
	out := append([]float64(nil), obs...)
	copy(out[2:4], goal)
	return out
}

// ComputeReward is 0 when achieved is within the tolerance of desired and −1 otherwise.
func (p *PointGoal) ComputeReward(achieved, desired []float64) float64 {
	dx := achieved[0] - desired[0]
	dy := achieved[1] - desired[1]
	if math.Hypot(dx, dy) <= pointGoalTolerance {
		return 0
	}
	return -1
}

func (p *PointGoal) observe() []float64 {
	return []float64{p.pos[0], p.pos[1], p.goal[0], p.goal[1]}
}
