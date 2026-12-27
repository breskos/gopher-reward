package dqn

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// The gates of DQN under method 2 of docs/gates.md, declared before the run:
// ten confirmation seeds (gate.ConfirmSeeds), cart-pole, 80,000 steps, double
// estimates, a soft target update (τ 0.01), learning rate 1e-3, the greedy
// policy of the returned network scored over 100 episodes with the evaluation
// seed 1001. A gate passes when the IQM meets the threshold and at least 70 %
// of the seeds meet it on their own.
//
//   - TestDQNGate, the default run: greedy return ≥ 200. The guide records that
//     about a third of the seeds learn the task and then forget it; the claim is
//     clear learning (random play scores about 22), not the maximum of 500.
//   - TestDQNKeepBestGate, the same run with KeepBest (a check of 10 episodes
//     every 5,000 steps on a separate environment): greedy return ≥ 475. On the
//     development seeds 61 to 84 it reached 500 on all 24.
//
// Before these gates DQN had a quality test on seed 1 (threshold 200) and a
// regression test on seeds 61 and 62; both stay.
func dqnGateScores(keepBest bool) ([]float64, error) {
	return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			return 0, err
		}
		cfg := Config{TotalSteps: 80_000, Double: true, TargetTau: 0.01, LearningRate: 1e-3, Seed: seed}
		if keepBest {
			cfg.KeepBest = true
			cfg.CheckEnv = func() env.Env {
				c, _ := envs.NewCartPole(nil)
				return c
			}
		}
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), e, Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
}

func TestDQNGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := dqnGateScores(false)
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "DQN greedy return on cart-pole", Threshold: 200})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

func TestDQNKeepBestGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := dqnGateScores(true)
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "DQN with KeepBest, greedy return on cart-pole", Threshold: 475})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
