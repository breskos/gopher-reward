package recurrent_test

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/recurrent"
)

// BenchmarkTrainRecurrentCartPole measures the environment steps per second of the
// recurrent PPO (GRU by default) on the cart-pole, for 20,000 steps per run.
func BenchmarkTrainRecurrentCartPole(b *testing.B) {
	const steps = 20000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := recurrent.Train(context.Background(), e, recurrent.Config{TotalSteps: steps, Seed: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}
