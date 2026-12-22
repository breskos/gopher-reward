package env_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// TestWrappersCompose stacks all three wrappers on cart-pole and checks the
// invariants that must hold for any rollout.
func TestWrappersCompose(t *testing.T) {
	base, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	scaled, err := env.ScaleObservation(base)
	if err != nil {
		t.Fatal(err)
	}
	rewarded, err := env.ScaleReward(scaled, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.TimeLimit(rewarded, 100)
	if err != nil {
		t.Fatal(err)
	}

	rng := rand.New(rand.NewPCG(5, 5))
	for episode := range 20 {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for {
			if !e.ObservationSpace().Contains(obs) {
				t.Fatalf("episode %d step %d: observation %v outside [-1, 1]", episode, n, obs)
			}
			st, err := e.Step([]float64{float64(rng.IntN(2))})
			if err != nil {
				t.Fatal(err)
			}
			n++
			if st.Reward != 0.5 {
				t.Fatalf("reward %v, want 0.5 per step", st.Reward)
			}
			if n > 100 {
				t.Fatalf("time limit not applied: %d steps", n)
			}
			obs = st.Observation
			if st.Done() {
				break
			}
		}
		if n > 100 {
			t.Fatal("episode longer than the time limit")
		}
	}
}

// TestScaleObservationMatchesFormula checks the affine scaling on random
// boxes and values, including values outside the bounds.
func TestScaleObservationMatchesFormula(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	for range 100 {
		low, high := []float64{rng.Float64()*-4 - 1}, []float64{rng.Float64()*4 + 1}
		box := mustBox(t, low, high)
		inner := &fixed{obs: box}
		e, err := env.ScaleObservation(inner)
		if err != nil {
			t.Fatal(err)
		}
		v := (rng.Float64()*2 - 1) * 10
		inner.value = []float64{v}
		got, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		want := math.Min(math.Max(2*(v-low[0])/(high[0]-low[0])-1, -1), 1)
		if math.Abs(got[0]-want) > 1e-12 {
			t.Fatalf("scale(%v) in [%v, %v] = %v, want %v", v, low[0], high[0], got[0], want)
		}
	}
}

// TestWrappersPassErrorsThrough checks that errors of the wrapped environment
// reach the caller unchanged.
func TestWrappersPassErrorsThrough(t *testing.T) {
	base, _ := envs.NewCartPole(nil)
	tl, _ := env.TimeLimit(base, 3)
	if _, err := tl.Step([]float64{0}); err != env.ErrNotReset {
		t.Fatalf("TimeLimit error = %v", err)
	}
	sr, _ := env.ScaleReward(base, 2)
	if _, err := sr.Step([]float64{0}); err != env.ErrNotReset {
		t.Fatalf("ScaleReward error = %v", err)
	}
	so, _ := env.ScaleObservation(base)
	if _, err := so.Step([]float64{0}); err != env.ErrNotReset {
		t.Fatalf("ScaleObservation error = %v", err)
	}
}
