package ars

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// The gates of ARS, version 2, declared before the run under method 2 of
// docs/gates.md: ten confirmation seeds; the final policy is scored over 50
// episodes with the evaluation seed 1001; a gate passes when the IQM meets the
// threshold and at least 70 % of the seeds meet it on their own. The settings
// are those of version 1, chosen on the tuning seeds 11 to 16 (see docs/ars.md):
//
//   - cart-pole: a linear policy, 300 iterations, a pool of 4 environments;
//     return ≥ 475.
//   - the pendulum: 8 hidden neurons, 12,000 iterations, 8 rollouts per
//     candidate, step 0.05, noise 0.2, a spread floor of 30, a pool of 8
//     environments; return ≥ −200.
//
// Version 1 asked for the threshold on the seeds 1 to 3 (cart-pole) and 61 to 65
// (the pendulum, after four failed seed sets); its results are in docs/gates.md.

// pool returns n fresh environments from mk.
func pool(n int, mk func() (env.Env, error)) ([]env.Env, error) {
	out := make([]env.Env, n)
	for i := range out {
		e, err := mk()
		if err != nil {
			return nil, err
		}
		out[i] = e
	}
	return out, nil
}

func arsGateScores(seeds []uint64, mk func() (env.Env, error), workers int, cfg Config) ([]float64, error) {
	return gate.Run(seeds, func(seed uint64) (float64, error) {
		workerEnvs, err := pool(workers, mk)
		if err != nil {
			return 0, err
		}
		run := cfg
		run.Seed = seed
		res, err := Train(context.Background(), workerEnvs, run, nil)
		if err != nil {
			return 0, err
		}
		ev, err := mk()
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), ev, res.Policy(), eval.Config{Episodes: 50, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
}

// TestARSSolvesCartPole is version 3 of the cart-pole gate, declared before
// its run: the setting and the threshold of version 2, on the seeds 111 to
// 120, after the fix that starts a linear policy at zero. Version 2 was not
// met (IQM 418): three seeds started from random weights with one action
// preferred by far more than the perturbations change, every candidate played
// the same, and the update stayed zero. On the development seeds 21 to 40 the
// fix took the solved seeds from 10 to 20.
func TestARSSolvesCartPole(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	mk := func() (env.Env, error) { return envs.NewCartPole(nil) }
	scores, err := arsGateScores(gate.NextSeeds, mk, 4, Config{Iterations: 300})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.NextSeeds, scores, gate.Criterion{Name: "ARS return on cart-pole", Threshold: 475})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

func TestARSSolvesPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	scores, err := arsGateScores(gate.ConfirmSeeds, mk, 8, Config{
		Iterations: 12000, Hidden: []int{8}, StepSize: 0.05, Noise: 0.2, Rollouts: 8, MinSpread: 30,
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "ARS return on the pendulum", Threshold: -200})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
