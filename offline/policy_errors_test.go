package offline

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// A policy queried with an observation of the wrong size returns a safe default
// instead of a panic.
func TestPoliciesDefendAgainstWrongObservationSizes(t *testing.T) {
	ctx := context.Background()
	data := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}, Reward: 1, Probability: 1},
		{State: []float64{1}, Action: []float64{1}, NextState: []float64{1}, Reward: 0, Probability: 1, Done: true},
	}
	wrong := []float64{0, 0, 0}
	for _, alg := range []string{CQL, IQL, BCQ} {
		res, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 5, Seed: 1, Hidden: []int{4}})
		if err != nil {
			t.Fatal(err)
		}
		if got := res.Policy(wrong); len(got) != 1 || got[0] != 0 {
			t.Errorf("%s policy on a wrong-size observation: %v, want the default [0]", alg, got)
		}
	}

	box, _ := space.NewBox([]float64{-1}, []float64{1})
	cont, err := TrainContinuousIQL(ctx, data, box, ContinuousConfig{TotalSteps: 5, Seed: 1, Hidden: []int{4}})
	if err != nil {
		t.Fatal(err)
	}
	if got := cont.Policy(wrong); len(got) != 1 || got[0] != 0 {
		t.Errorf("continuous IQL policy on a wrong-size observation: %v, want the default [0]", got)
	}

	sp, _ := space.NewDiscrete(2)
	bc, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: 5, Seed: 1, Hidden: []int{4}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bc.Probs(wrong); err == nil {
		t.Error("Probs accepted a wrong-size observation")
	}
	if _, err := bc.Act(wrong); err == nil {
		t.Error("Act accepted a wrong-size observation")
	}
}
