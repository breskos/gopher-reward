package recurrent

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// The policy of a result keeps the network's state across the steps of an
// episode and starts anew after Reset; it plays what Net does by hand.
func TestResultPolicyKeepsTheState(t *testing.T) {
	ctx := context.Background()
	e, err := envs.NewDelayedCue(3, nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(ctx, e, Config{TotalSteps: 256, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	p := res.Policy()
	obs := [][]float64{{1, 0}, {0, 0}, {0, 0}, {0, 1}}
	for round := range 2 {
		p.Reset()
		s := res.Net.NewState()
		for k, o := range obs {
			y, next, err := res.Net.Step(s, o)
			if err != nil {
				t.Fatal(err)
			}
			s = next
			want := []float64{float64(argmax(y))}
			if got := p.Act(o); !slices.Equal(got, want) {
				t.Fatalf("round %d step %d: policy %v, net %v", round, k, got, want)
			}
		}
	}
	if got := p.Act([]float64{1}); got != nil {
		t.Errorf("a wrong-size observation gave %v, want nil", got)
	}
	if _, err := eval.RunStateful(ctx, e, res.Policy(), eval.Config{Episodes: 3, Seed: 1}); err != nil {
		t.Fatal(err)
	}
	dq, err := TrainDQN(ctx, e, DQNConfig{TotalSteps: 300, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := eval.RunStateful(ctx, e, dq.Policy(), eval.Config{Episodes: 3, Seed: 1}); err != nil {
		t.Fatal(err)
	}
}

// A Gaussian policy plays its mean, clipped to the box, without calling Reset
// first.
func TestResultPolicyClipsTheMean(t *testing.T) {
	ctx := context.Background()
	e, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(ctx, e, Config{TotalSteps: 256, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	box := e.ActionSpace().(space.Box)
	obs, err := e.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	a := res.Policy().Act(obs)
	if len(a) != 1 || a[0] < box.Low()[0] || a[0] > box.High()[0] {
		t.Fatalf("action %v outside the box", a)
	}
}
