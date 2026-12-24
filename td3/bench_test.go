package td3_test

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/td3"
)

// BenchmarkTrainPendulum measures the environment steps per second of TD3 on the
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
		if _, err := td3.Train(context.Background(), e, td3.Config{TotalSteps: steps, Seed: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(steps*b.N)/time.Since(start).Seconds(), "steps/s")
}
