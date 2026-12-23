package pg_test

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/pg"
)

// BenchmarkTrainPPOCartPole measures the environment steps per second of PPO on
// the cart-pole with the default settings, for 20,000 steps per run.
func BenchmarkTrainPPOCartPole(b *testing.B) {
	const steps = 20000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := pg.Train(context.Background(), e, pg.Config{Method: pg.PPO, TotalSteps: steps, Seed: 1}, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}
