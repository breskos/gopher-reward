package sac

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// TestSACGate is the gate of SAC under method 2 of docs/gates.md, declared
// before the run: the pendulum, 15,000 steps with the default settings, ten
// confirmation seeds; the deterministic policy is scored over 50 episodes with
// the evaluation seed 1001. Passes when the IQM is at least −200 and at least
// 70 % of the seeds reach −200. Random play scores about −1200; the development
// seeds 1 to 8 scored −175 to −183. The quality test on seed 1 (−300) stays.
func TestSACGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		res, err := Train(context.Background(), e, Config{TotalSteps: 15000, Seed: seed})
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 50, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "SAC deterministic return on the pendulum", Threshold: -200})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
