package datatest

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

// TestBanditExampleLogFollowsTheLogger checks the decisions that the bandit-ope
// example reads. The logger of that example never learns, so it always plays
// action 0 greedily: propensity 0.85 for action 0 and 0.05 for the others.
func TestBanditExampleLogFollowsTheLogger(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "examples", "bandit-ope", "logged.csv"))
	if len(rows) != 20000 {
		t.Fatalf("%d decisions, want 20000", len(rows))
	}
	for i, r := range rows {
		want := 0.05
		if r["action"] == 0 {
			want = 0.85
		}
		if math.Abs(r["propensity"]-want) > 1e-12 {
			t.Fatalf("decision %d: action %v with propensity %v, want %v", i, r["action"], r["propensity"], want)
		}
		if r["next_x1"] != r["x1"] || r["next_x2"] != r["x2"] || r["next_x3"] != r["x3"] {
			t.Fatalf("decision %d: the next context differs from the bandit's observation", i)
		}
	}
}

// TestCartPoleExampleSetFollowsTheRule loads the transitions that the cartpole
// example saves. The example's heuristic pushes towards the lean of the pole,
// so every logged action follows that rule. The set is made by the example
// binary, not by internal/datagen, so the test runs only against a checkout.
func TestCartPoleExampleSetFollowsTheRule(t *testing.T) {
	dir := os.Getenv("GOPHER_REWARD_DATA")
	if dir == "" {
		t.Skip("the cart-pole example set is made by the example binary; set GOPHER_REWARD_DATA to check it")
	}
	l, err := transition.Load(filepath.Join(dir, "examples", "cartpole", "transitions.json"))
	if err != nil {
		t.Fatal(err)
	}
	trs := l.Snapshot()
	if len(trs) != 5000 {
		t.Fatalf("%d transitions, want 5000 (10 episodes of 500 steps)", len(trs))
	}
	for i, tr := range trs {
		want := 0.0
		if tr.State[2]+0.5*tr.State[3] > 0 {
			want = 1
		}
		if tr.Action[0] != want {
			t.Fatalf("transition %d: action %v, the rule says %v", i, tr.Action[0], want)
		}
		if tr.Probability != 1 {
			t.Fatalf("transition %d: probability %v", i, tr.Probability)
		}
	}
}
