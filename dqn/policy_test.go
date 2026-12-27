package dqn

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"
)

// Result.Policy is Greedy of Q, or MaskedGreedy with the run's mask; the
// branching result's is BranchGreedy.
func TestResultPolicyMatchesTheRun(t *testing.T) {
	ctx := context.Background()
	obs := []float64{0.01, -0.02, 0.03, 0.04}
	res, err := Train(ctx, mustCart(t), Config{TotalSteps: 200, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got, want := res.Policy()(obs), Greedy(res.Q)(obs); !slices.Equal(got, want) {
		t.Errorf("policy %v, Greedy %v", got, want)
	}
	onlyLeft := func([]float64) []bool { return []bool{true, false} }
	masked, err := Train(ctx, mustCart(t), Config{TotalSteps: 200, Seed: 1, ActionMask: onlyLeft})
	if err != nil {
		t.Fatal(err)
	}
	if got := masked.Policy()(obs); !slices.Equal(got, []float64{0}) {
		t.Errorf("masked policy chose %v, want the only allowed action 0", got)
	}
	br, err := TrainBranching(ctx, dials(t), Config{TotalSteps: 200, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	d := dials(t)
	o, err := d.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	if got, want := br.Policy()(o), BranchGreedy(br.Q, br.Sizes)(o); !slices.Equal(got, want) {
		t.Errorf("branching policy %v, BranchGreedy %v", got, want)
	}
}

func TestTrainRejectsANilEnvironment(t *testing.T) {
	if _, err := Train(context.Background(), nil, Config{TotalSteps: 10}); err == nil {
		t.Error("Train accepted a nil environment")
	}
	if _, err := TrainBranching(context.Background(), nil, Config{TotalSteps: 10}); err == nil {
		t.Error("TrainBranching accepted a nil environment")
	}
}
