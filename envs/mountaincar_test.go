package envs

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func TestMountainCarRejectsMisuse(t *testing.T) {
	m, err := NewMountainCar(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("step before reset: %v", err)
	}
	if _, err := m.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("reset without rng: %v", err)
	}
	if _, err := m.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Step([]float64{1.5}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("action 1.5: %v", err)
	}
}

func TestMountainCarRewardAndGoal(t *testing.T) {
	m, _ := NewMountainCar(nil)
	rng := rand.New(rand.NewPCG(2, 2))
	if _, err := m.Reset(rng); err != nil {
		t.Fatal(err)
	}
	st, err := m.Step([]float64{0.5})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(st.Reward-(-0.1*0.25)) > 1e-12 {
		t.Fatalf("reward %v, want −0.025", st.Reward)
	}
	// Full force against the car's motion pumps energy into the swing (the
	// car alone cannot climb the slope), so it reaches the flag in a few
	// hundred steps. Then check the terminal step and that the episode is over.
	var last env.Step
	steps := 0
	obs := m.observe()
	for !last.Done() && steps < mcMaxSteps {
		u := 1.0
		if obs[1] < 0 {
			u = -1
		}
		last, err = m.Step([]float64{u})
		if err != nil {
			t.Fatal(err)
		}
		obs = last.Observation
		steps++
	}
	if !last.Terminated || last.Truncated {
		t.Fatalf("no termination at the flag after %d steps (position %v)", steps, last.Observation)
	}
	if last.Reward < 99 {
		t.Fatalf("goal reward %v, want about +100", last.Reward)
	}
	if _, err := m.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("step after the goal: %v", err)
	}
}

func TestMountainCarTruncatesAtTheLimit(t *testing.T) {
	m, _ := NewMountainCar(nil)
	if _, err := m.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	var st env.Step
	var err error
	for range mcMaxSteps {
		st, err = m.Step([]float64{0})
		if err != nil {
			t.Fatal(err)
		}
	}
	if !st.Truncated || st.Terminated {
		t.Fatalf("after %d idle steps: truncated %v terminated %v", mcMaxSteps, st.Truncated, st.Terminated)
	}
}

func TestMountainCarIsReproducible(t *testing.T) {
	run := func() []float64 {
		m, _ := NewMountainCar(nil)
		rng := rand.New(rand.NewPCG(7, 7))
		obs, _ := m.Reset(rng)
		out := append([]float64(nil), obs...)
		for i := range 200 {
			st, err := m.Step([]float64{math.Sin(float64(i))})
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, st.Observation...)
			if st.Done() {
				break
			}
		}
		return out
	}
	a, b := run(), run()
	if len(a) != len(b) {
		t.Fatalf("lengths %d and %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("episodes differ at %d", i)
		}
	}
}
