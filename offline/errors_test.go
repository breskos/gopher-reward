package offline

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Every entry point refuses a cancelled context and inconsistent input, without
// learning anything.
func TestEntryPointsRefuseCancelledAndBadInput(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}, Reward: 1, Probability: 1},
		{State: []float64{1}, Action: []float64{1}, NextState: []float64{1}, Reward: 0, Probability: 1, Done: true},
	}
	bad := []transition.Transition{{State: []float64{0}, Action: []float64{0.5}, NextState: []float64{0}}}

	if _, err := BehaviourCloning(cancelled, data, sp, BCConfig{TotalSteps: 10}); err == nil {
		t.Error("behaviour cloning ignores a cancelled context")
	}
	if _, err := BehaviourCloning(context.Background(), data, sp, BCConfig{TotalSteps: 10, Hidden: []int{0}}); err == nil {
		t.Error("behaviour cloning accepts a zero-width layer")
	}
	if _, err := BehaviourCloning(context.Background(), bad, sp, BCConfig{TotalSteps: 10}); err == nil {
		t.Error("behaviour cloning accepts fractional discrete actions")
	}
	if _, err := BehaviourCloning(context.Background(), data, box, BCConfig{TotalSteps: 10}); err != nil {
		// Box with discrete-valued actions is fine; the empty case is covered below.
		t.Logf("box clone: %v", err)
	}
	if _, err := BehaviourCloning(context.Background(), nil, sp, BCConfig{TotalSteps: 10}); err == nil {
		t.Error("behaviour cloning accepts an empty log")
	}

	for _, alg := range []string{CQL, IQL, BCQ} {
		if _, err := TrainDiscrete(cancelled, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 10}); err == nil {
			t.Errorf("%s ignores a cancelled context", alg)
		}
		if _, err := TrainDiscrete(context.Background(), bad, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 10}); err == nil {
			t.Errorf("%s accepts a fractional action", alg)
		}
	}
	if _, err := TrainDiscrete(context.Background(), data, 0, DiscreteConfig{TotalSteps: 10}); err == nil {
		t.Error("zero actions accepted")
	}

	if _, err := TrainContinuousIQL(cancelled, data, box, ContinuousConfig{TotalSteps: 10}); err == nil {
		t.Error("continuous IQL ignores a cancelled context")
	}
	empty, _ := space.NewBox([]float64{1}, []float64{1})
	if _, err := TrainContinuousIQL(context.Background(), data, empty, ContinuousConfig{TotalSteps: 10}); err == nil {
		t.Error("continuous IQL accepts an empty action range")
	}
	if _, err := TrainContinuousIQL(context.Background(), data, box, ContinuousConfig{TotalSteps: 10, Tau: 2}); err == nil {
		t.Error("continuous IQL accepts Tau above one")
	}
}

// A continuous log must have states of one size and actions of the box's size.
func TestContinuousLogsAreChecked(t *testing.T) {
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	ctx := context.Background()
	ragged := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}, Probability: 1},
		{State: []float64{0, 1}, Action: []float64{0}, NextState: []float64{0, 1}, Probability: 1},
	}
	if _, err := BehaviourCloning(ctx, ragged, box, BCConfig{TotalSteps: 5}); err == nil {
		t.Error("behaviour cloning accepts states of different sizes")
	}
	wide := []transition.Transition{
		{State: []float64{0}, Action: []float64{0, 1}, NextState: []float64{0}, Probability: 1},
	}
	if _, err := BehaviourCloning(ctx, wide, box, BCConfig{TotalSteps: 5}); err == nil {
		t.Error("behaviour cloning accepts two action values for a one-dimensional box")
	}
	if _, err := TrainContinuousIQL(ctx, wide, box, ContinuousConfig{TotalSteps: 5}); err == nil {
		t.Error("continuous IQL accepts two action values for a one-dimensional box")
	}
}
