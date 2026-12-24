package envs

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

// heavy is a pendulum whose step costs a fixed amount of work, to measure the
// pool on an expensive environment. The work does not change the dynamics.
type heavy struct {
	*Pendulum
	work int
	sink float64 // per environment, so the goroutines do not share a cache line
}

func (h *heavy) Step(action []float64) (env.Step, error) {
	x := 0.0
	for i := range h.work {
		x += float64(i) * 1e-9
	}
	h.sink += x
	return h.Pendulum.Step(action)
}

func benchPool(b *testing.B, n, work int) {
	envs := make([]env.Env, n)
	rngs := make([]*rand.Rand, n)
	for i := range n {
		p, err := NewPendulum(nil)
		if err != nil {
			b.Fatal(err)
		}
		envs[i] = &heavy{Pendulum: p, work: work}
		rngs[i] = rand.New(rand.NewPCG(uint64(i), 1))
	}
	pool, err := env.NewPool(envs...)
	if err != nil {
		b.Fatal(err)
	}
	if _, err := pool.Reset(rngs); err != nil {
		b.Fatal(err)
	}
	actions := make([][]float64, n)
	for i := range actions {
		actions[i] = []float64{0.5}
	}
	b.ResetTimer()
	for range b.N {
		if _, err := pool.Step(actions); err != nil {
			// The episode ends after 200 steps: reset and continue.
			if _, err := pool.Reset(rngs); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func BenchmarkPoolCheap1(b *testing.B) { benchPool(b, 1, 0) }
func BenchmarkPoolCheap8(b *testing.B) { benchPool(b, 8, 0) }
func BenchmarkPoolHeavy1(b *testing.B) { benchPool(b, 1, 20000) }
func BenchmarkPoolHeavy8(b *testing.B) { benchPool(b, 8, 20000) }
