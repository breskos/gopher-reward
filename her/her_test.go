package her

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

var (
	errReset = errors.New("reset failed")
	errStep  = errors.New("step failed")
)

// faultGoal wraps a goal environment and fails its reset, or its step after failAt steps.
type faultGoal struct {
	envs.GoalEnv
	resetFails bool
	failAt     int
	steps      int
}

func (f *faultGoal) Reset(rng *rand.Rand) ([]float64, error) {
	if f.resetFails {
		return nil, errReset
	}
	return f.GoalEnv.Reset(rng)
}

func (f *faultGoal) Step(a []float64) (env.Step, error) {
	f.steps++
	if f.failAt > 0 && f.steps >= f.failAt {
		return env.Step{}, errStep
	}
	return f.GoalEnv.Step(a)
}

// discreteGoal has a discrete action space, which Collect cannot sample.
type discreteGoal struct{ envs.GoalEnv }

type discreteSpace struct{ space.Space }

func (discreteGoal) ActionSpace() space.Space { return discreteSpace{} }

func point(t *testing.T) envs.GoalEnv {
	t.Helper()
	p, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// oracle steps towards the desired goal; it reaches the goal within the episode.
func oracle(e envs.GoalEnv) func([]float64) []float64 {
	return func(obs []float64) []float64 {
		g := e.DesiredGoal(obs)
		a := e.AchievedGoal(obs)
		out := make([]float64, 2)
		for i := range out {
			out[i] = math.Max(-1, math.Min(1, (g[i]-a[i])/0.1))
		}
		return out
	}
}

func TestCollectRecordsEveryStepOfEachEpisode(t *testing.T) {
	ctx := context.Background()
	eps, err := Collect(ctx, point(t), nil, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(eps) != 3 {
		t.Fatalf("%d episodes, want 3", len(eps))
	}
	for i, ep := range eps {
		if len(ep) != 50 {
			t.Errorf("episode %d has %d steps, want 50", i, len(ep))
		}
		for _, tr := range ep {
			if tr.Done || tr.Probability != 1 || len(tr.State) != 4 || len(tr.Action) != 2 {
				t.Fatalf("episode %d: transition %+v", i, tr)
			}
		}
		// The next state of a step is the state of the next one.
		for j := 1; j < len(ep); j++ {
			for k := range ep[j].State {
				if ep[j].State[k] != ep[j-1].NextState[k] {
					t.Fatalf("episode %d step %d: state does not follow the previous step", i, j)
				}
			}
		}
	}
}

func TestCollectWithAPolicyUsesItsActions(t *testing.T) {
	e := point(t)
	eps, err := Collect(context.Background(), e, oracle(e), 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(eps) != 1 {
		t.Fatal("no episode")
	}
	if got := eps[0][0].Action; len(got) != 2 {
		t.Fatalf("action %v", got)
	}
}

func TestCollectReportsItsFailures(t *testing.T) {
	ctx := context.Background()
	if _, err := Collect(ctx, nil, nil, 1, 1); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := Collect(ctx, point(t), nil, 0, 1); err == nil {
		t.Error("zero episodes accepted")
	}
	if _, err := Collect(ctx, discreteGoal{point(t)}, nil, 1, 1); err == nil {
		t.Error("a nil policy with a discrete action space accepted")
	}
	if _, err := Collect(ctx, &faultGoal{GoalEnv: point(t), resetFails: true}, nil, 1, 1); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v", err)
	}
	if _, err := Collect(ctx, &faultGoal{GoalEnv: point(t), failAt: 5}, nil, 1, 1); !errors.Is(err, errStep) {
		t.Errorf("step: error %v", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Collect(cancelled, point(t), nil, 1, 1); !errors.Is(err, context.Canceled) {
		t.Errorf("cancellation: error %v", err)
	}
}

func TestRelabelCountsAndRewardsTheCopies(t *testing.T) {
	e := point(t)
	eps, err := Collect(context.Background(), e, nil, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := Relabel(eps, e, 0, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(plain) != 2*50 {
		t.Fatalf("k=0 gives %d transitions, want %d", len(plain), 2*50)
	}
	// Each step but the last of an episode gets k copies.
	relabelled, err := Relabel(eps, e, 4, 4)
	if err != nil {
		t.Fatal(err)
	}
	if want := 2*50 + 2*49*4; len(relabelled) != want {
		t.Fatalf("k=4 gives %d transitions, want %d", len(relabelled), want)
	}
	// A copy asks for a goal reached later, and its reward matches that goal.
	for _, tr := range relabelled {
		goal := e.DesiredGoal(tr.State)
		if want := e.ComputeReward(e.AchievedGoal(tr.NextState), goal); tr.Reward != want {
			t.Fatalf("reward %g for goal %v, want %g", tr.Reward, goal, want)
		}
		if e.DesiredGoal(tr.NextState)[0] != goal[0] || e.DesiredGoal(tr.NextState)[1] != goal[1] {
			t.Fatalf("next state asks for another goal than the state")
		}
	}
}

func TestRelabelRejectsBadInput(t *testing.T) {
	if _, err := Relabel(nil, nil, 1, 1); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := Relabel(nil, point(t), -1, 1); err == nil {
		t.Error("negative k accepted")
	}
	// An episode of one step has no later goal, so it is copied with no relabelling.
	one := []Episode{{transition.Transition{State: []float64{0, 0, 0, 0}, NextState: []float64{0, 0, 0, 0}}}}
	out, err := Relabel(one, point(t), 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 1 {
		t.Errorf("a one-step episode gives %d transitions, want 1", len(out))
	}
}

func TestSuccessCountsEpisodesThatReachTheGoal(t *testing.T) {
	ctx := context.Background()
	e := point(t)
	rate, err := Success(ctx, e, oracle(e), 20, 5)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 1 {
		t.Errorf("the oracle succeeds in %.2f of the episodes, want 1", rate)
	}
	still, err := Success(ctx, e, func([]float64) []float64 { return []float64{0, 0} }, 20, 5)
	if err != nil {
		t.Fatal(err)
	}
	if still != 0 {
		t.Errorf("a policy that does not move succeeds in %.2f of the episodes", still)
	}
}

func TestSuccessReportsItsFailures(t *testing.T) {
	ctx := context.Background()
	e := point(t)
	stay := func([]float64) []float64 { return []float64{0, 0} }
	if _, err := Success(ctx, nil, stay, 1, 1); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := Success(ctx, e, nil, 1, 1); err == nil {
		t.Error("nil policy accepted")
	}
	if _, err := Success(ctx, e, stay, 0, 1); err == nil {
		t.Error("zero episodes accepted")
	}
	if _, err := Success(ctx, &faultGoal{GoalEnv: e, resetFails: true}, stay, 1, 1); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v", err)
	}
	if _, err := Success(ctx, &faultGoal{GoalEnv: e, failAt: 3}, stay, 1, 1); !errors.Is(err, errStep) {
		t.Errorf("step: error %v", err)
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Success(cancelled, e, stay, 1, 1); !errors.Is(err, context.Canceled) {
		t.Errorf("cancellation: error %v", err)
	}
}
