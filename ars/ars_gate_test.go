package ars

import (
	"context"
	"fmt"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

// The gate configurations were fixed on the tuning seeds 11 to 13 before this
// test was written. The gate seeds 1 to 3 were not used for tuning.

// TestARSSolvesCartPole needs a linear policy and 300 iterations, and must
// reach the return of the maximum episode length.
func TestARSSolvesCartPole(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	for _, seed := range []uint64{1, 2, 3} {
		res, err := Train(context.Background(), cartPoles(t, 4), Config{Iterations: 300, Seed: seed}, nil)
		if err != nil {
			t.Fatal(err)
		}
		ev, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), ev, res.Policy(), eval.Config{Episodes: 20, Seed: 100 + seed})
		if err != nil {
			t.Fatal(err)
		}
		if sum.MeanReturn < 475 {
			t.Errorf("seed %d: mean return %.1f, want at least 475", seed, sum.MeanReturn)
		}
	}
}

// TestARSSolvesPendulum uses a network with 8 hidden neurons, 12,000 iterations,
// 8 rollouts per candidate and a spread floor of 30. The sweep on the tuning
// seeds 11 to 16 chose the rollouts, step and floor (see docs/ars.md); the run
// length was raised after the seed 52 of the previous gate stayed on a plateau
// until about iteration 5,000. The gate runs on the seeds 61 to 65, which no run
// used before. The earlier gates failed on the seeds 21 to 25, 31 to 35 and 51 to 55.
func TestARSSolvesPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	var failed []string
	for _, seed := range []uint64{61, 62, 63, 64, 65} {
		res, err := Train(context.Background(), pendulums(t, 8), Config{
			Iterations: 12000, Hidden: []int{8}, StepSize: 0.05, Noise: 0.2, Rollouts: 8, MinSpread: 30, Seed: seed,
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		ev, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), ev, res.Policy(), eval.Config{Episodes: 20, Seed: 100 + seed})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("seed %d: mean return %.1f", seed, sum.MeanReturn)
		if sum.MeanReturn < -200 {
			failed = append(failed, fmt.Sprintf("seed %d: %.1f", seed, sum.MeanReturn))
		}
	}
	if len(failed) > 0 {
		t.Errorf("ARS pendulum gate not met (threshold -200): %v", failed)
	}
}
