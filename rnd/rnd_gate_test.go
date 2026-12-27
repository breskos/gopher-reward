package rnd

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/pg"
)

// sparseGridScores trains PPO for 200,000 steps on the 20×20 sparse grid
// (episodes of 200 steps) on every confirmation seed, with the bonus when
// bonus is true, and returns 1 for each seed whose greedy policy reaches the
// goal on the grid without the bonus and 0 for the others.
func sparseGridScores(bonus bool) ([]float64, error) {
	return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		g, err := envs.NewSparseGrid(20, 200)
		if err != nil {
			return 0, err
		}
		var e env.Env = g
		if bonus {
			b, err := New(2, Config{Seed: seed})
			if err != nil {
				return 0, err
			}
			if e, err = Wrap(g, b); err != nil {
				return 0, err
			}
		}
		res, err := pg.Train(context.Background(), e, pg.Config{Method: pg.PPO, TotalSteps: 200_000, Seed: seed}, nil)
		if err != nil {
			return 0, err
		}
		test, err := envs.NewSparseGrid(20, 200)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), test, pg.Greedy(res.Actor), eval.Config{Episodes: 1, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
}

// TestRNDGate is the gate of v0.36, declared before the run under method 2 of
// docs/gates.md. PPO (defaults, 200,000 steps) learns the 20×20 sparse grid,
// where a random walk finds the goal in well under 1 % of the episodes, with
// the bonus (Coef 1, the defaults) and without it, on each confirmation seed.
// The score of a seed is 1 when the greedy policy then reaches the goal and 0
// when not. The gate has two clauses: with the bonus, at least 70 % of the
// seeds reach the goal (IQM at least 0.5); and the probability that a seed
// with the bonus scores more than one without it has a lower end above 0.5.
// On the development seeds 1 to 3 the greedy policy reached the goal on 3 of
// 3 with the bonus (Coef 1), 2 of 3 with Coef 0.1 and 1 of 3 without.
func TestRNDGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	with, err := sparseGridScores(true)
	if err != nil {
		t.Fatal(err)
	}
	without, err := sparseGridScores(false)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("seeds %v: goal reached with the bonus %v, without %v", gate.ConfirmSeeds, with, without)
	r, err := gate.Judge(gate.ConfirmSeeds, with, gate.Criterion{Name: "goal reached by PPO with the bonus", Threshold: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
	iv, err := gate.Improvement(with, without)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that the bonus helps: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("the bonus is not shown to help: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
