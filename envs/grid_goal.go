package envs

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// gridGoalSteps is the length of an episode of GridGoal; it is truncated there.
const gridGoalSteps = 30

// GridGoal is a goal-conditioned environment with discrete actions: an agent on
// an n×n grid is asked to reach a goal cell. The actions are stay, up, down,
// right and left, and a move off the grid leaves the agent where it is. The
// reward is 0 when the agent stands on the goal and −1 elsewhere, so it is
// sparse. Each episode draws a start and a different goal uniformly and lasts 30
// steps; reaching the goal does not end it.
//
// The observation is (x, y, gx, gy), each coordinate scaled from the grid to
// [−1, 1]. It is the discrete counterpart of PointGoal, for the discrete learners
// (package dqn) with hindsight experience replay.
type GridGoal struct {
	n        int
	obsSpace space.Box
	actSpace space.Discrete
	pos      [2]int
	goal     [2]int
	ready    bool
	finished bool
	steps    int
}

var _ GoalEnv = (*GridGoal)(nil)

// gridMoves are the displacements of the actions: stay, up, down, right, left.
var gridMoves = [5][2]int{{0, 0}, {0, 1}, {0, -1}, {1, 0}, {-1, 0}}

// NewGridGoal returns a grid of n×n cells, n at least 2.
func NewGridGoal(n int) (*GridGoal, error) {
	if n < 2 {
		return nil, fmt.Errorf("envs: a grid needs at least 2 cells per side, got %d; with one cell the goal is always reached", n)
	}
	obs, err := space.NewBox([]float64{-1, -1, -1, -1}, []float64{1, 1, 1, 1})
	must.OK(err)
	act, err := space.NewDiscrete(len(gridMoves))
	must.OK(err)
	return &GridGoal{n: n, obsSpace: obs, actSpace: act}, nil
}

// ObservationSpace returns the box of (x, y, gx, gy).
func (g *GridGoal) ObservationSpace() space.Space { return g.obsSpace }

// ActionSpace returns the five moves.
func (g *GridGoal) ActionSpace() space.Space { return g.actSpace }

// Reset places the agent and the goal on different cells, uniformly.
func (g *GridGoal) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	g.pos = g.cell(rng)
	for {
		g.goal = g.cell(rng)
		if g.goal != g.pos {
			break
		}
	}
	g.ready = true
	g.finished = false
	g.steps = 0
	return g.observe(), nil
}

func (g *GridGoal) cell(rng *rand.Rand) [2]int {
	return [2]int{rng.IntN(g.n), rng.IntN(g.n)}
}

// Step moves the agent by the chosen move, staying on the grid, and returns the
// reward of the new cell against the goal.
func (g *GridGoal) Step(action []float64) (env.Step, error) {
	if !g.ready {
		return env.Step{}, env.ErrNotReset
	}
	if g.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !g.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}
	m := gridMoves[int(action[0])]
	g.pos[0] = clampCell(g.pos[0]+m[0], g.n)
	g.pos[1] = clampCell(g.pos[1]+m[1], g.n)
	g.steps++
	truncated := g.steps >= gridGoalSteps
	g.finished = truncated
	return env.Step{
		Observation: g.observe(),
		Reward:      g.reward(g.pos, g.goal),
		Truncated:   truncated,
	}, nil
}

func clampCell(v, n int) int {
	return max(0, min(n-1, v))
}

// AchievedGoal returns the cell in the observation.
func (g *GridGoal) AchievedGoal(obs []float64) []float64 { return append([]float64(nil), obs[:2]...) }

// DesiredGoal returns the goal cell in the observation.
func (g *GridGoal) DesiredGoal(obs []float64) []float64 { return append([]float64(nil), obs[2:4]...) }

// WithGoal returns the observation with its goal replaced; the goal is given in
// the observation's scale.
func (g *GridGoal) WithGoal(obs, goal []float64) []float64 {
	out := append([]float64(nil), obs...)
	copy(out[2:4], goal)
	return out
}

// ComputeReward is 0 when achieved and desired are the same cell and −1
// otherwise. Both are in the observation's scale, so they are compared exactly.
func (g *GridGoal) ComputeReward(achieved, desired []float64) float64 {
	if achieved[0] == desired[0] && achieved[1] == desired[1] {
		return 0
	}
	return -1
}

// reward is ComputeReward on cells.
func (g *GridGoal) reward(pos, goal [2]int) float64 {
	if pos == goal {
		return 0
	}
	return -1
}

func (g *GridGoal) observe() []float64 {
	scale := func(c int) float64 { return 2*float64(c)/float64(g.n-1) - 1 }
	return []float64{scale(g.pos[0]), scale(g.pos[1]), scale(g.goal[0]), scale(g.goal[1])}
}
