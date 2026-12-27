package envs

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// SparseGrid is an exploration task: an agent starts in the corner (0, 0) of an
// n×n grid and must find the opposite corner. The reward is 1 for the step that
// reaches it, which ends the episode, and 0 for every other step, so nothing
// guides the agent before it has found the goal once. An episode is truncated
// after maxSteps steps. The actions are up, down, right and left; a move off
// the grid leaves the agent where it is. The observation is (x, y), each scaled
// from the grid to [−1, 1].
//
// A random walk rarely reaches the far corner of a large grid within the
// limit: on 20×20 with 200 steps it does in about 0.4 % of the episodes. It is
// the task of the random network distillation gate (package rnd).
type SparseGrid struct {
	n, maxSteps int
	obsSpace    space.Box
	actSpace    space.Discrete
	pos         [2]int
	steps       int
	ready, over bool
}

// sparseMoves are the displacements of the actions: up, down, right, left.
var sparseMoves = [4][2]int{{0, 1}, {0, -1}, {1, 0}, {-1, 0}}

// NewSparseGrid returns a grid of n×n cells, n at least 2, whose episodes are
// truncated after maxSteps steps, at least 1.
func NewSparseGrid(n, maxSteps int) (*SparseGrid, error) {
	if n < 2 {
		return nil, fmt.Errorf("envs: a sparse grid needs at least 2 cells per side, got %d", n)
	}
	if maxSteps < 1 {
		return nil, fmt.Errorf("envs: a sparse grid needs at least 1 step per episode, got %d; 2·(n−1) steps are needed to reach the goal", maxSteps)
	}
	obs, err := space.NewBox([]float64{-1, -1}, []float64{1, 1})
	must.OK(err)
	act, err := space.NewDiscrete(len(sparseMoves))
	must.OK(err)
	return &SparseGrid{n: n, maxSteps: maxSteps, obsSpace: obs, actSpace: act}, nil
}

// ObservationSpace returns the box of (x, y).
func (g *SparseGrid) ObservationSpace() space.Space { return g.obsSpace }

// ActionSpace returns the four moves.
func (g *SparseGrid) ActionSpace() space.Space { return g.actSpace }

// Reset places the agent in the corner (0, 0). The start does not depend on
// rng, which must still be given, as for every environment.
func (g *SparseGrid) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	g.pos, g.steps, g.ready, g.over = [2]int{}, 0, true, false
	return g.observe(), nil
}

// Step moves the agent and returns 1 when it reaches the goal.
func (g *SparseGrid) Step(action []float64) (env.Step, error) {
	if !g.ready {
		return env.Step{}, env.ErrNotReset
	}
	if g.over {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !g.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}
	m := sparseMoves[int(action[0])]
	g.pos[0] = clampCell(g.pos[0]+m[0], g.n)
	g.pos[1] = clampCell(g.pos[1]+m[1], g.n)
	g.steps++
	st := env.Step{Observation: g.observe()}
	if g.pos == [2]int{g.n - 1, g.n - 1} {
		st.Reward, st.Terminated = 1, true
	} else if g.steps >= g.maxSteps {
		st.Truncated = true
	}
	g.over = st.Done()
	return st, nil
}

func (g *SparseGrid) observe() []float64 {
	s := float64(g.n - 1)
	return []float64{2*float64(g.pos[0])/s - 1, 2*float64(g.pos[1])/s - 1}
}
