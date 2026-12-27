package dqn

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
)

// Gate settings of branching DQN, version 2, declared before the run under
// method 2 of docs/gates.md. The dials environment has ten steps per episode and
// a best return of 10. Branching DQN trains for 20,000 steps on each confirmation
// seed; the score is the mean return of the last fifth of the training episodes,
// as in version 1. The gate passes when the IQM is at least 8.5 and at least
// 70 % of the seeds reach 8.5.
//
// Version 1 asked for 8.5 on each of the seeds 1 to 3 and was met (9.65, 9.71,
// 9.62); its result is kept in docs/gates.md.
const (
	branchGateSteps = 20000
	branchGateScore = 8.5
)

// TestBranchingGate is skipped under -short.
func TestBranchingGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		d, err := envs.NewDials()
		if err != nil {
			return 0, err
		}
		cfg := Config{
			TotalSteps: branchGateSteps, Hidden: []int{64}, BufferSize: 20000, BatchSize: 64,
			Warmup: 500, TargetEvery: 200, LearningRate: 1e-3, Seed: seed, EpsilonSteps: 10000,
		}
		res, err := TrainBranching(context.Background(), d, cfg)
		if err != nil {
			return 0, err
		}
		n := len(res.Returns)
		sum := 0.0
		for _, r := range res.Returns[n*4/5:] {
			sum += r
		}
		return sum / float64(n-n*4/5), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, scores, gate.Criterion{Name: "branching DQN, last fifth on the dials", Threshold: branchGateScore})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
