package td3

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// The training entry points refuse a cancelled context, invalid settings and logs
// that do not match the space.
func TestTD3EntryPointsRefuseBadInput(t *testing.T) {
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	e, _ := envs.NewPendulum(nil)
	if _, err := Train(cancelled, e, Config{TotalSteps: 10}); err == nil {
		t.Error("train ignores a cancelled context")
	}
	if _, err := Train(context.Background(), e, Config{TotalSteps: 10, Tau: 2}); err == nil {
		t.Error("train accepts Tau above one")
	}
	if _, err := Train(context.Background(), e, Config{TotalSteps: 10, Hidden: []int{0}}); err == nil {
		t.Error("train accepts a zero-width layer")
	}
	cart, _ := envs.NewCartPole(nil)
	if _, err := Train(context.Background(), cart, Config{TotalSteps: 10}); err == nil {
		t.Error("train accepts a discrete action space")
	}

	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := []transition.Transition{{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}, Probability: 1}}
	if _, err := TrainOffline(cancelled, data, box, Config{TotalSteps: 10}); err == nil {
		t.Error("offline ignores a cancelled context")
	}
	flat, _ := space.NewBox([]float64{1}, []float64{1})
	if _, err := TrainOffline(context.Background(), data, flat, Config{TotalSteps: 10}); err == nil {
		t.Error("offline accepts an empty action range")
	}
	ragged := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}, Probability: 1},
		{State: []float64{0, 1}, Action: []float64{0}, NextState: []float64{0, 1}, Probability: 1},
	}
	if _, err := TrainOffline(context.Background(), ragged, box, Config{TotalSteps: 10}); err == nil {
		t.Error("offline accepts states of different sizes")
	}
}

// Deterministic returns the zero action when the actor cannot take the observation.
func TestDeterministicDefendsAgainstWrongObservationSize(t *testing.T) {
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 5, Warmup: 1, Hidden: []int{4}, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	got := Deterministic(res)([]float64{0, 0, 0, 0, 0})
	if len(got) != 1 || got[0] != 0 {
		t.Fatalf("wrong-size observation gave %v, want the zero action", got)
	}
}

func TestTD3ConfigRejectsBadSettings(t *testing.T) {
	bad := []Config{
		{LearningRate: math.Inf(1)},
		{PolicyDelay: -1},
		{BehaviourWeight: -1},
		{ConservativeSamples: -1},
	}
	for i, cfg := range bad {
		if _, err := cfg.withDefaults(); err == nil {
			t.Errorf("config %d accepted: %+v", i, cfg)
		}
	}
}
