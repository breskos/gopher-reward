package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestHookValidatesItsInputs(t *testing.T) {
	e, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Hook(nil, 4, 1); err == nil {
		t.Error("nil environment: no error")
	}
	if _, err := Hook(e, -1, 1); err == nil {
		t.Error("negative k: no error")
	}
}

// The hook returns only the copies: k per step except the last one, each one
// rewarded for its own goal.
func TestHookReturnsFutureCopiesOnly(t *testing.T) {
	e, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	eps, err := Collect(context.Background(), e, nil, 1, 5)
	if err != nil {
		t.Fatal(err)
	}
	ep := eps[0]
	hook, err := Hook(e, 3, 9)
	if err != nil {
		t.Fatal(err)
	}
	out := hook(ep)
	if want := (len(ep) - 1) * 3; len(out) != want {
		t.Fatalf("got %d copies, want %d", len(out), want)
	}
	for _, c := range out {
		want := e.ComputeReward(e.AchievedGoal(c.NextState), e.DesiredGoal(c.NextState))
		if c.Reward != want {
			t.Fatalf("copy reward %g, recomputed %g", c.Reward, want)
		}
	}
	zero, err := Hook(e, 0, 9)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(zero(ep)); n != 0 {
		t.Errorf("k = 0 returned %d transitions", n)
	}
}
