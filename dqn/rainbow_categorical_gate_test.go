package dqn

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/stats"
)

// TestRainbowCategoricalGate is the gate of the categorical Rainbow (v0.40),
// declared before its run under method 2 of docs/gates.md. RainbowCategorical(0,
// 100) trains for 80,000 steps on cart-pole on each confirmation seed, and its
// greedy policy is scored on 100 episodes, as in the Rainbow gate v2. It passes
// when the interquartile mean of the scores is at least 400 (of 500) and at
// least 70 % of the seeds reach 400 on their own. The probability that it
// beats the quantile preset on the same seeds is logged for information; it is
// not part of the gate.
//
// On the development seeds 4 to 8 it scored 500.0, 494.0, 475.6, 500.0 and
// 466.3; the categorical distribution alone (Atoms 51, one-step targets) scored
// 9.4, 62.3, 20.7, 10.0 and 82.2 there.
//
// Result of the declared run: met, IQM 500 [496, 500], every seed at 400 or
// more (103: 478, all others 500); probability 0.76 of beating the quantile
// preset, which scored 162.6 to 500 on the same seeds.
func TestRainbowCategoricalGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten Rainbow policies, run without -short")
	}
	scores, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			return 0, err
		}
		run := RainbowCategorical(0, 100)
		run.TotalSteps, run.Seed = rainbowSteps, seed
		res, err := Train(context.Background(), e, run)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), e, res.Policy(), eval.Config{Episodes: 100, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "categorical Rainbow greedy return on cart-pole", Threshold: rainbowScore})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
	quantile, err := confirmScores("rainbow", Rainbow())
	if err != nil {
		t.Fatal(err)
	}
	poi, err := stats.ProbabilityOfImprovement(stats.Scores{scores}, stats.Scores{quantile})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("quantile preset on the same seeds: %v; probability that the categorical one is better: %.2f", quantile, poi)
}
