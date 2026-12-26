package dqn

import (
	"context"
	"testing"
)

// Gate settings, fixed before the first run. The dials environment has ten steps
// per episode and a best return of 10. The gate asks for a mean return of at least
// 8.5 in the last fifth of training on seeds 1 to 3, after 20,000 steps.
const (
	branchGateSteps = 20000
	branchGateScore = 8.5
)

// TestBranchingGate trains branching DQN on the dials environment on seeds 1 to 3.
// The test is skipped under -short.
func TestBranchingGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains three policies, run without -short")
	}
	for seed := uint64(1); seed <= 3; seed++ {
		cfg := Config{
			TotalSteps: branchGateSteps, Hidden: []int{64}, BufferSize: 20000, BatchSize: 64,
			Warmup: 500, TargetEvery: 200, LearningRate: 1e-3, Seed: seed, EpsilonSteps: 10000,
		}
		res, err := TrainBranching(context.Background(), dials(t), cfg)
		if err != nil {
			t.Fatal(err)
		}
		n := len(res.Returns)
		sum := 0.0
		for _, r := range res.Returns[n*4/5:] {
			sum += r
		}
		mean := sum / float64(n-n*4/5)
		t.Logf("seed %d: mean return of the last fifth %.2f over %d episodes", seed, mean, n-n*4/5)
		if mean < branchGateScore {
			t.Errorf("seed %d: mean return %.2f in the last fifth is below %.1f", seed, mean, branchGateScore)
		}
	}
}
