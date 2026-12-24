package sac

import (
	"context"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

// The hook is called once per finished episode, with the episode's transitions
// in order, each one starting where the previous one ended.
func TestRelabelSeesEveryEpisodeInOrder(t *testing.T) {
	e, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	var lengths []int
	cfg := Config{
		TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 1000, Hidden: []int{8}, Seed: 3,
		Relabel: func(ep []transition.Transition) []transition.Transition {
			lengths = append(lengths, len(ep))
			for i := 1; i < len(ep); i++ {
				for j := range ep[i].State {
					if ep[i].State[j] != ep[i-1].NextState[j] {
						t.Errorf("episode step %d does not start where step %d ended", i, i-1)
						return nil
					}
				}
			}
			return nil
		},
	}
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(lengths) != len(res.Returns) || len(lengths) == 0 {
		t.Fatalf("hook called %d times for %d episodes", len(lengths), len(res.Returns))
	}
	for _, n := range lengths {
		if n != 50 {
			t.Errorf("episode of %d steps, want 50", n)
		}
	}
}

// Transitions the hook returns are added to the buffer, so training goes on.
func TestRelabelledTransitionsTrainTheLearner(t *testing.T) {
	e, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 1000, Hidden: []int{8}, Seed: 3,
		Relabel: func(ep []transition.Transition) []transition.Transition {
			return []transition.Transition{ep[0]}
		},
	}
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.Updates == 0 {
		t.Fatal("no updates")
	}
}

// A relabelled transition that does not fit the buffer is an error, not a panic.
func TestRelabelledTransitionsMustFitTheBuffer(t *testing.T) {
	e, err := envs.NewPointGoal()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{
		TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 1000, Hidden: []int{8}, Seed: 3,
		Relabel: func(ep []transition.Transition) []transition.Transition {
			return []transition.Transition{{State: []float64{0}, Action: ep[0].Action, NextState: []float64{0}}}
		},
	}
	_, err = Train(context.Background(), e, cfg)
	if err == nil || !strings.Contains(err.Error(), "relabelled transition") {
		t.Fatalf("got %v, want a relabelled transition error", err)
	}
}
