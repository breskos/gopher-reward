package pg

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// TestMultiDiscreteGate is the gate of the multi-discrete policy: PPO trains on
// the dials for 8000 steps on each confirmation seed, and the greedy policy
// is scored over 50 episodes. Declared before the run: the IQM of the greedy
// returns must be at least 9 of 10, and 70 % of the seeds must reach 9.
func TestMultiDiscreteGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewDials()
		if err != nil {
			return 0, err
		}
		cfg := Config{Method: PPO, TotalSteps: 8000, Rollout: 200, Hidden: []int{32}, Epochs: 4, MiniBatch: 50, LearningRate: 3e-3, Seed: seed}
		res, err := Train(context.Background(), e, cfg, nil)
		if err != nil {
			return 0, err
		}
		ev, err := envs.NewDials()
		if err != nil {
			return 0, err
		}
		s, err := eval.Run(context.Background(), ev, MultiGreedy(res.Actor, []int{envs.DialsSettings, envs.DialsSettings}), eval.Config{Episodes: 50, Seed: 1001})
		return s.MeanReturn, err
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "PPO multi-discrete dials greedy return", Threshold: 9})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
