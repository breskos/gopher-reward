package dqn_test

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
)

// BenchmarkTrainCartPole measures the environment steps per second of DQN on the
// cart-pole with the default settings, for 5,000 steps per run.
func BenchmarkTrainCartPole(b *testing.B) {
	const steps = 5000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := dqn.Train(context.Background(), e, dqn.Config{TotalSteps: steps, Seed: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}

// BenchmarkTrainCartPoleRainbow is BenchmarkTrainCartPole with the Rainbow preset,
// which uses the trunk-and-head learner.
func BenchmarkTrainCartPoleRainbow(b *testing.B) {
	const steps = 5000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			b.Fatal(err)
		}
		cfg := dqn.Rainbow()
		cfg.TotalSteps, cfg.Seed = steps, 1
		if _, err := dqn.Train(context.Background(), e, cfg); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}
