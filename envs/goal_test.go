package envs

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func newGoal(t *testing.T) *PointGoal {
	t.Helper()
	p, err := NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestPointGoalLayoutAndSpaces(t *testing.T) {
	p := newGoal(t)
	if p.ObservationSpace().Dim() != 4 || p.ActionSpace().Dim() != 2 {
		t.Fatalf("dims %d and %d, want 4 and 2", p.ObservationSpace().Dim(), p.ActionSpace().Dim())
	}
	obs, err := p.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	if len(obs) != 4 || !p.ObservationSpace().Contains(obs) {
		t.Fatalf("observation %v", obs)
	}
	if got := p.AchievedGoal(obs); got[0] != obs[0] || got[1] != obs[1] {
		t.Errorf("achieved %v of %v", got, obs)
	}
	if got := p.DesiredGoal(obs); got[0] != obs[2] || got[1] != obs[3] {
		t.Errorf("desired %v of %v", got, obs)
	}
	// The returned goals are copies, not views of the observation.
	g := p.DesiredGoal(obs)
	g[0] = 99
	if obs[2] == 99 {
		t.Error("DesiredGoal aliases the observation")
	}
	a := p.AchievedGoal(obs)
	a[0] = 99
	if obs[0] == 99 {
		t.Error("AchievedGoal aliases the observation")
	}
}

func TestPointGoalWithGoalReplacesOnlyTheGoal(t *testing.T) {
	p := newGoal(t)
	obs := []float64{0.1, 0.2, 0.3, 0.4}
	out := p.WithGoal(obs, []float64{-0.5, 0.6})
	if out[0] != 0.1 || out[1] != 0.2 || out[2] != -0.5 || out[3] != 0.6 {
		t.Errorf("WithGoal gave %v", out)
	}
	if obs[2] != 0.3 {
		t.Error("WithGoal changed its input")
	}
}

func TestPointGoalRewardIsSparse(t *testing.T) {
	p := newGoal(t)
	if got := p.ComputeReward([]float64{0, 0}, []float64{0.03, 0.04}); got != 0 {
		t.Errorf("within the tolerance: %g", got)
	}
	if got := p.ComputeReward([]float64{0, 0}, []float64{0.5, 0}); got != -1 {
		t.Errorf("outside the tolerance: %g", got)
	}
	// Exactly on the tolerance counts as reached.
	if got := p.ComputeReward([]float64{0, 0}, []float64{0.05, 0}); got != 0 {
		t.Errorf("on the tolerance: %g", got)
	}
}

func TestPointGoalStepRules(t *testing.T) {
	p := newGoal(t)
	if _, err := p.Step([]float64{0, 0}); !errors.Is(err, env.ErrNotReset) {
		t.Errorf("step before reset: %v", err)
	}
	rng := rand.New(rand.NewPCG(2, 2))
	if _, err := p.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Step([]float64{2}); !errors.Is(err, env.ErrInvalidAction) {
		t.Errorf("an action of the wrong size: %v", err)
	}
	for i := 0; i < pointGoalSteps-1; i++ {
		if _, err := p.Step([]float64{0, 0}); err != nil {
			t.Fatal(err)
		}
	}
	st, err := p.Step([]float64{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if !st.Truncated || st.Terminated || !st.Done() {
		t.Errorf("the last step: %+v, want truncated", st)
	}
	if _, err := p.Step([]float64{0, 0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Errorf("step after the end: %v", err)
	}
	if _, err := p.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if _, err := p.Step([]float64{0, 0}); err != nil {
		t.Errorf("step after a reset: %v", err)
	}
}

func TestPointGoalMovesAndClipsAtTheEdge(t *testing.T) {
	p := newGoal(t)
	if _, err := p.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	p.pos[0], p.pos[1] = 0.98, 0
	st, err := p.Step([]float64{1, 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(st.Observation[0]-1) > 1e-12 || math.Abs(st.Observation[1]-0.05) > 1e-12 {
		t.Errorf("position %v, want (1, 0.05): clipped at the edge", st.Observation[:2])
	}
	// An action outside the box is refused, and the point does not move.
	p.pos[0], p.pos[1] = 0, 0
	if _, err := p.Step([]float64{50, -50}); !errors.Is(err, env.ErrInvalidAction) {
		t.Errorf("an action outside the box: %v", err)
	}
	if p.pos[0] != 0 || p.pos[1] != 0 {
		t.Errorf("the point moved to %v on a refused action", p.pos)
	}
}

func TestPointGoalRewardOfTheStep(t *testing.T) {
	p := newGoal(t)
	if _, err := p.Reset(rand.New(rand.NewPCG(4, 4))); err != nil {
		t.Fatal(err)
	}
	p.pos[0], p.pos[1] = 0, 0
	p.goal[0], p.goal[1] = 0.1, 0
	st, err := p.Step([]float64{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if st.Reward != -1 {
		t.Errorf("reward %g before reaching the goal", st.Reward)
	}
	p.goal[0], p.goal[1] = 0, 0
	st, err = p.Step([]float64{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	if st.Reward != 0 {
		t.Errorf("reward %g on the goal", st.Reward)
	}
}
