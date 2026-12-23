package envs_test

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// benchStep measures one environment step, resetting when an episode ends, and
// reports the allocations per step.
func benchStep(b *testing.B, e env.Env, action []float64) {
	rng := rand.New(rand.NewPCG(1, 2))
	obs, err := e.Reset(rng)
	if err != nil {
		b.Fatal(err)
	}
	_ = obs
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		st, err := e.Step(action)
		if err != nil {
			b.Fatal(err)
		}
		if st.Done() {
			if _, err := e.Reset(rng); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkCartPoleStep(b *testing.B) {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		b.Fatal(err)
	}
	benchStep(b, e, []float64{1})
}

func BenchmarkPendulumStep(b *testing.B) {
	e, err := envs.NewPendulum(nil)
	if err != nil {
		b.Fatal(err)
	}
	benchStep(b, e, []float64{0.5})
}

func BenchmarkMountainCarStep(b *testing.B) {
	e, err := envs.NewMountainCar(nil)
	if err != nil {
		b.Fatal(err)
	}
	benchStep(b, e, []float64{1})
}
