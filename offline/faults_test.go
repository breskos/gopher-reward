package offline

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// smallLog returns 40 transitions with two-value states, one-value actions in {0, 1}
// and the given reward. The states are multiplied by scale.
func smallLog(reward, scale float64) []transition.Transition {
	var out []transition.Transition
	for i := range 40 {
		s := []float64{scale * float64(i%5) / 5, scale * float64(i%3) / 3}
		ns := []float64{scale * float64((i+1)%5) / 5, scale * float64(i%3) / 3}
		out = append(out, transition.Transition{
			State: s, Action: []float64{float64(i % 2)}, NextState: ns,
			Reward: reward, Probability: 0.5, Done: i%7 == 6,
		})
	}
	return out
}

// countdownCtx reports cancellation after left calls to Err, so a learner whose
// loop checks the context once per step can finish its first phase and fail in its second.
type countdownCtx struct {
	context.Context
	left int
}

func (c *countdownCtx) Err() error {
	if c.left <= 0 {
		return context.Canceled
	}
	c.left--
	return nil
}

// A learning rate this large, or inputs and rewards this large, make the weights or
// the losses overflow. The learners report the non-finite gradient as an error,
// naming the stage that failed.
func TestTrainingDivergenceIsReportedAsAnError(t *testing.T) {
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	discrete := func(alg string, data []transition.Transition, lr float64) func() error {
		return func() error {
			_, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 60, Hidden: []int{8}, BatchSize: 16, LearningRate: lr, Seed: 1})
			return err
		}
	}
	cases := []struct {
		name, stage string
		run         func() error
	}{
		{"behaviour cloning, discrete", "offline: behaviour cloning", func() error {
			_, err := BehaviourCloning(ctx, smallLog(0, 1), sp, BCConfig{TotalSteps: 60, Hidden: []int{8}, BatchSize: 16, LearningRate: 1e300, Seed: 1})
			return err
		}},
		{"behaviour cloning, box", "offline: behaviour cloning", func() error {
			_, err := BehaviourCloning(ctx, smallLog(0, 1), box, BCConfig{TotalSteps: 60, Hidden: []int{8}, BatchSize: 16, LearningRate: 1e300, Seed: 1})
			return err
		}},
		{"cql", "offline: cql", discrete(CQL, smallLog(1e300, 1), 1)},
		{"iql value", "offline: iql value", discrete(IQL, smallLog(0, 1e100), 1e20)},
		{"iql q", "offline: iql q", discrete(IQL, smallLog(0, 1), 1e100)},
		{"bcq", "offline: bcq", discrete(BCQ, smallLog(1e300, 1), 1e10)},
		{"continuous iql value", "offline: iql value", func() error {
			_, err := TrainContinuousIQL(ctx, smallLog(0, 1e100), box, ContinuousConfig{TotalSteps: 60, Hidden: []int{8}, BatchSize: 16, LearningRate: 1e20, Seed: 1})
			return err
		}},
		{"continuous iql critic", "offline: iql critic", func() error {
			_, err := TrainContinuousIQL(ctx, smallLog(0, 1), box, ContinuousConfig{TotalSteps: 60, Hidden: []int{8}, BatchSize: 16, LearningRate: 1e300, Seed: 1})
			return err
		}},
	}
	for _, c := range cases {
		err := c.run()
		if !errors.Is(err, nn.ErrNonFinite) {
			t.Errorf("%s: error %v, want a non-finite error", c.name, err)
			continue
		}
		if !strings.HasPrefix(err.Error(), c.stage) {
			t.Errorf("%s: error %q does not name the stage %q", c.name, err, c.stage)
		}
	}
}

// A zero-width hidden layer is a configuration error, reported by every learner
// that builds a network from the configuration.
func TestNetworkConstructionErrorsAreReported(t *testing.T) {
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := smallLog(0, 1)
	zero := []int{0}
	if _, err := BehaviourCloning(ctx, data, box, BCConfig{TotalSteps: 5, Hidden: zero}); err == nil {
		t.Error("behaviour cloning on a box accepts a zero-width layer")
	}
	if _, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: 5, Hidden: zero}); err == nil {
		t.Error("behaviour cloning on discrete actions accepts a zero-width layer")
	}
	for _, alg := range []string{CQL, IQL, BCQ} {
		if _, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 5, Hidden: zero}); err == nil {
			t.Errorf("%s accepts a zero-width layer", alg)
		}
	}
	if _, err := TrainContinuousIQL(ctx, data, box, ContinuousConfig{TotalSteps: 5, Hidden: zero}); err == nil {
		t.Error("continuous IQL accepts a zero-width layer")
	}
}

// Cancellation is observed inside each learner's loop, after the phase before it
// has finished.
func TestCancellationStopsEachLoop(t *testing.T) {
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := BehaviourCloning(cancelled, smallLog(0, 1), box, BCConfig{TotalSteps: 10}); !errors.Is(err, context.Canceled) {
		t.Errorf("behaviour cloning on a box: error %v, want context.Canceled", err)
	}

	// Behaviour cloning checks the context once per step, so the countdown lets
	// its ten steps finish and cancels the first step of the BCQ loop.
	countdown := &countdownCtx{Context: context.Background(), left: 10}
	if _, err := TrainDiscrete(countdown, smallLog(0, 1), 2, DiscreteConfig{Algorithm: BCQ, TotalSteps: 10}); !errors.Is(err, context.Canceled) {
		t.Errorf("bcq: error %v, want context.Canceled from its own loop", err)
	}
}

// Behaviour cloning has defaults for its steps and checks its inputs.
func TestBehaviourCloningDefaultsAndChecks(t *testing.T) {
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := smallLog(0, 1)

	if _, err := BehaviourCloning(ctx, data, sp, BCConfig{Hidden: []int{4}}); err != nil {
		t.Errorf("the default number of steps fails: %v", err)
	}
	if _, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: -1}); err == nil {
		t.Error("negative steps accepted")
	}
	if _, err := BehaviourCloning(ctx, data, box, BCConfig{TotalSteps: 5, BatchSize: -1}); err == nil {
		t.Error("negative batch size accepted")
	}
	if _, err := BehaviourCloning(ctx, nil, box, BCConfig{TotalSteps: 5}); err == nil {
		t.Error("an empty log accepted on a box")
	}
	if _, err := BehaviourCloning(ctx, data, otherSpace{sp}, BCConfig{TotalSteps: 5}); err == nil {
		t.Error("an unsupported action space accepted")
	}
}

// otherSpace is a space that is neither discrete nor a box.
type otherSpace struct{ space.Space }
