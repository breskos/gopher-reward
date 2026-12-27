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

// Train reports every update with the mean return of its episodes; TrainDQN
// reports every episode.
func TestProgress(t *testing.T) {
	ctx := context.Background()
	e, err := envs.NewDelayedCue(2, nil)
	if err != nil {
		t.Fatal(err)
	}
	var its []Iteration
	res, err := Train(ctx, e, Config{TotalSteps: 64, EpisodesPerUpdate: 4, Seed: 1, Progress: func(it Iteration) { its = append(its, it) }})
	if err != nil {
		t.Fatal(err)
	}
	if len(its) == 0 || len(its)*4 != len(res.Returns) {
		t.Fatalf("%d updates reported for %d episodes of 4 per update", len(its), len(res.Returns))
	}
	for i, it := range its {
		r := res.Returns[4*i : 4*i+4]
		if want := (r[0] + r[1] + r[2] + r[3]) / 4; it.Index != i+1 || it.MeanReturn != want {
			t.Fatalf("update %d reported as %+v, want mean %v", i, it, want)
		}
	}
	if its[len(its)-1].Steps != res.Steps {
		t.Fatalf("last report at %d steps, the run took %d", its[len(its)-1].Steps, res.Steps)
	}
	pend, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	its = nil
	if _, err := Train(ctx, pend, Config{TotalSteps: 200, EpisodesPerUpdate: 1, Seed: 1, Progress: func(it Iteration) { its = append(its, it) }}); err != nil {
		t.Fatal(err)
	}
	if len(its) != 1 {
		t.Fatalf("continuous: %d updates reported, want 1", len(its))
	}

	var eps []Episode
	dq, err := TrainDQN(ctx, e, DQNConfig{TotalSteps: 300, Seed: 1, Progress: func(ep Episode) { eps = append(eps, ep) }})
	if err != nil {
		t.Fatal(err)
	}
	if len(eps) == 0 || len(eps) != len(dq.Returns) {
		t.Fatalf("%d episodes reported, %d finished", len(eps), len(dq.Returns))
	}
	for i, ep := range eps {
		if ep.Index != i+1 || ep.Return != dq.Returns[i] {
			t.Fatalf("episode %d reported as %+v, return %v", i, ep, dq.Returns[i])
		}
	}
}
