package envs

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func TestSparseGrid(t *testing.T) {
	if _, err := NewSparseGrid(1, 10); err == nil {
		t.Error("a grid of one cell was accepted")
	}
	if _, err := NewSparseGrid(3, 0); err == nil {
		t.Error("zero steps were accepted")
	}
	g, err := NewSparseGrid(3, 10)
	if err != nil {
		t.Fatal(err)
	}
	if g.ObservationSpace().Dim() != 2 || g.ActionSpace().Dim() != 1 {
		t.Fatal("spaces")
	}
	if _, err := g.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Errorf("step before reset: %v", err)
	}
	if _, err := g.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Errorf("nil rng: %v", err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	obs, err := g.Reset(rng)
	if err != nil || obs[0] != -1 || obs[1] != -1 {
		t.Fatalf("start %v, %v", obs, err)
	}
	if _, err := g.Step([]float64{7}); !errors.Is(err, env.ErrInvalidAction) {
		t.Errorf("invalid action: %v", err)
	}
	// Left stays on the grid; right, right, up, up reaches the goal.
	st, _ := g.Step([]float64{3})
	if st.Observation[0] != -1 || st.Reward != 0 || st.Done() {
		t.Fatalf("left at the edge: %+v", st)
	}
	for _, a := range []float64{2, 2, 0} {
		if st, _ = g.Step([]float64{a}); st.Done() {
			t.Fatalf("done too early: %+v", st)
		}
	}
	st, _ = g.Step([]float64{0})
	if st.Reward != 1 || !st.Terminated || st.Observation[0] != 1 || st.Observation[1] != 1 {
		t.Fatalf("at the goal: %+v", st)
	}
	if _, err := g.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Errorf("step after the end: %v", err)
	}
	// Without reaching the goal the episode is truncated.
	if _, err := g.Reset(rng); err != nil {
		t.Fatal(err)
	}
	for i := range 10 {
		st, _ = g.Step([]float64{1})
		if st.Done() != (i == 9) {
			t.Fatalf("step %d: done %v", i, st.Done())
		}
	}
	if !st.Truncated || st.Terminated || st.Reward != 0 {
		t.Fatalf("truncated step %+v", st)
	}
}

// A random walk rarely finds the far corner of the 20×20 grid within 400
// steps, as the documentation says.
func TestSparseGridIsHardForARandomWalk(t *testing.T) {
	g, _ := NewSparseGrid(20, 200)
	rng := rand.New(rand.NewPCG(3, 4))
	found := 0
	const episodes = 2000
	for range episodes {
		if _, err := g.Reset(rng); err != nil {
			t.Fatal(err)
		}
		for {
			st, _ := g.Step([]float64{float64(rng.IntN(4))})
			if st.Done() {
				if st.Terminated {
					found++
				}
				break
			}
		}
	}
	rate := float64(found) / episodes
	t.Logf("a random walk finds the goal in %.2f %% of the episodes", 100*rate)
	if rate > 0.01 {
		t.Fatalf("a random walk finds the goal in %.1f %% of the episodes, want at most 1 %%", 100*rate)
	}
}
