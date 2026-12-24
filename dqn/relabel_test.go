package dqn

import (
	"context"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

func TestRelabelSeesEveryEpisodeInOrder(t *testing.T) {
	e, err := envs.NewChain(4, nil)
	if err != nil {
		t.Fatal(err)
	}
	var episodes [][]transition.Transition
	cfg := Config{TotalSteps: 300, Warmup: 10, BatchSize: 8, Seed: 1, Hidden: []int{8}, BufferSize: 1000,
		Relabel: func(ep []transition.Transition) []transition.Transition {
			episodes = append(episodes, append([]transition.Transition(nil), ep...))
			return nil
		}}
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	total := 0
	for i, ep := range episodes {
		total += len(ep)
		for j := 1; j < len(ep); j++ {
			if ep[j].State[0] != ep[j-1].NextState[0] {
				t.Fatalf("episode %d: step %d does not start where step %d ended", i, j, j-1)
			}
		}
	}
	// Relabel is called at the end of an episode, so the steps of the unfinished
	// last episode are not in it.
	if total == 0 || total > res.Steps {
		t.Fatalf("Relabel saw %d steps of the run's %d", total, res.Steps)
	}
	if len(episodes) != len(res.Returns) {
		t.Fatalf("Relabel saw %d episodes, the run finished %d", len(episodes), len(res.Returns))
	}
}

func TestRelabelNeedsOneStep(t *testing.T) {
	e, err := envs.NewChain(4, nil)
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{TotalSteps: 10, NSteps: 3, Relabel: func(ep []transition.Transition) []transition.Transition { return nil }}
	if _, err := Train(context.Background(), e, cfg); err == nil {
		t.Fatal("Relabel with NSteps 3 must be refused")
	}
}

func TestRelabelledTransitionsMustHaveOneAction(t *testing.T) {
	e, err := envs.NewChain(4, nil)
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{TotalSteps: 200, Warmup: 1, BatchSize: 4, Seed: 1, Hidden: []int{8},
		Relabel: func(ep []transition.Transition) []transition.Transition {
			if len(ep) == 0 {
				return nil
			}
			bad := ep[0]
			bad.Action = []float64{0, 1}
			return []transition.Transition{bad}
		}}
	if _, err := Train(context.Background(), e, cfg); err == nil || !strings.Contains(err.Error(), "one action index") {
		t.Fatalf("a relabelled transition with two actions must be refused, got %v", err)
	}
}

func TestRelabelledTransitionsTrainTheLearner(t *testing.T) {
	e, err := envs.NewChain(4, nil)
	if err != nil {
		t.Fatal(err)
	}
	relabelled := 0
	cfg := Config{TotalSteps: 2000, Warmup: 50, BatchSize: 16, Seed: 2, Hidden: []int{16},
		Relabel: func(ep []transition.Transition) []transition.Transition {
			relabelled += len(ep)
			return append([]transition.Transition(nil), ep...)
		}}
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if relabelled != res.Steps {
		t.Fatalf("relabelled %d steps, want %d", relabelled, res.Steps)
	}
}
