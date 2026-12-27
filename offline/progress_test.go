package offline

import (
	"context"
	"slices"
	"testing"

	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Every offline learner reports its progress every ReportEvery gradient steps
// and after the last one.
func TestProgressEveryThousandStepsAndAtTheEnd(t *testing.T) {
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{1}, Reward: 1, Probability: 0.5},
		{State: []float64{1}, Action: []float64{1}, NextState: []float64{0}, Reward: 0, Probability: 0.5, Done: true},
	}
	const total = 2500
	want := []int{1000, 2000, 2500}
	run := func(name string, train func(progress func(Iteration)) error) {
		var got []int
		if err := train(func(it Iteration) {
			if it.TotalSteps != total {
				t.Errorf("%s: TotalSteps %d, want %d", name, it.TotalSteps, total)
			}
			got = append(got, it.Steps)
		}); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s reported after %v steps, want %v", name, got, want)
		}
	}
	run("cloning", func(p func(Iteration)) error {
		_, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: total, Hidden: []int{4}, Progress: p})
		return err
	})
	run("box cloning", func(p func(Iteration)) error {
		_, err := BehaviourCloning(ctx, data, box, BCConfig{TotalSteps: total, Hidden: []int{4}, Progress: p})
		return err
	})
	for _, alg := range []string{CQL, IQL, BCQ} {
		run(alg, func(p func(Iteration)) error {
			_, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: total, Hidden: []int{4}, Progress: p})
			return err
		})
	}
	run("continuous IQL", func(p func(Iteration)) error {
		_, err := TrainContinuousIQL(ctx, data, box, ContinuousConfig{TotalSteps: total, Hidden: []int{4}, Progress: p})
		return err
	})
	run("MARWIL", func(p func(Iteration)) error {
		_, err := MARWIL(ctx, data, sp, MARWILConfig{TotalSteps: total, Hidden: []int{4}, Progress: p})
		return err
	})
}
