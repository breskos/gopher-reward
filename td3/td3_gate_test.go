package td3

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// The gates of TD3 and DDPG under method 2 of docs/gates.md, declared before
// the run: the pendulum, 15,000 steps (warm-up 1,000), ten confirmation seeds;
// the deterministic policy is scored over 50 episodes with the evaluation seed
// 1001. Each passes when the IQM is at least −200 and at least 70 % of the seeds
// reach −200. Random play scores about −1200; on seed 1 TD3 reached −181 and
// DDPG −178. The quality tests on seed 1 (−300 and −400) stay.
func pendulumGateScores(cfg Config) ([]float64, error) {
	return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		run := cfg
		run.TotalSteps, run.Warmup, run.Seed = 15000, 1000, seed
		res, err := Train(context.Background(), e, run)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 50, Seed: 1001})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
}

func TestTD3Gate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := pendulumGateScores(Config{})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "TD3 deterministic return on the pendulum", Threshold: -200})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

func TestDDPGGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := pendulumGateScores(Config{DDPG: true})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "DDPG deterministic return on the pendulum", Threshold: -200})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
