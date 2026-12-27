package sac

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
)

// TestREDQGate is the gate of v0.29, declared before the run under method 2
// of docs/gates.md. SAC (the defaults) and REDQ (REDQ true with the defaults
// of ten critics and subsets of two, five updates a step) train for 10,000
// steps on the pendulum on each confirmation seed. The score of a run is the
// number of steps until the mean of five training episodes reaches −200, and
// 10,200 when it never does. The gate passes when the probability that a REDQ
// run needs fewer steps than a SAC run has a 95 % bootstrap interval whose
// lower end is above 0.5. The steps of both are reported. The allocation
// budget of SAC's default configuration is a test of its own and holds
// unchanged. On the development seeds 1 to 3 SAC needed 4,600, 5,000 and
// 6,400 steps, REDQ with five updates a step 2,600, 2,800 and 3,200.
func TestREDQGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	const budget = 10000
	steps := func(cfg Config) ([]float64, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
			e, err := envs.NewPendulum(nil)
			if err != nil {
				return 0, err
			}
			run := cfg
			run.TotalSteps, run.Seed = budget, seed
			res, err := Train(context.Background(), e, run)
			if err != nil {
				return 0, err
			}
			n := stepsToReturn(res.Returns, -200)
			if n < 0 {
				n = budget + 200
			}
			return float64(n), nil
		})
	}
	sacSteps, err := steps(Config{})
	if err != nil {
		t.Fatal(err)
	}
	redqSteps, err := steps(Config{REDQ: true, UpdatesPerStep: 5})
	if err != nil {
		t.Fatal(err)
	}
	neg := func(v []float64) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = -x
		}
		return out
	}
	iv, err := gate.Improvement(neg(redqSteps), neg(sacSteps))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("steps to −200 per seed %v: SAC %v, REDQ %v; medians SAC %.0f, REDQ %.0f",
		gate.ConfirmSeeds, sacSteps, redqSteps, gate.Median(sacSteps), gate.Median(redqSteps))
	t.Logf("probability that REDQ is faster: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("REDQ is not shown faster: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
