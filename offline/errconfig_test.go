package offline

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{1}, Reward: 1, Probability: 0.5},
		{State: []float64{1}, Action: []float64{1}, NextState: []float64{0}, Reward: 0, Probability: 0.5, Done: true},
	}
	check := func(name string, err error) {
		if !errors.Is(err, ErrConfig) {
			t.Errorf("%s: %v, want an ErrConfig", name, err)
		}
	}
	_, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: -1})
	check("cloning", err)
	_, err = TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: "x", TotalSteps: 1})
	check("discrete", err)
	_, err = TrainContinuousIQL(ctx, data, box, ContinuousConfig{Gamma: 2})
	check("continuous", err)
	_, err = MARWIL(ctx, data, sp, MARWILConfig{TotalSteps: -1})
	check("MARWIL", err)
}
