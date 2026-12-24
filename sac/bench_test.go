package sac_test

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/sac"
)

// BenchmarkTrainPendulum measures the environment steps per second of SAC on the
// pendulum with the default settings, for 3,000 steps per run.
func BenchmarkTrainPendulum(b *testing.B) {
	const steps = 3000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := sac.Train(context.Background(), e, sac.Config{TotalSteps: steps, Seed: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}

// BenchmarkDiscreteSACCartPole does the same for the discrete variant.
func BenchmarkDiscreteSACCartPole(b *testing.B) {
	const steps = 3000
	b.ReportAllocs()
	start := time.Now()
	for range b.N {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := sac.TrainDiscrete(context.Background(), e, sac.DiscreteConfig{TotalSteps: steps, Seed: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}
