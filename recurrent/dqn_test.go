package recurrent

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestDQNConfigChecks(t *testing.T) {
	c, err := DQNConfig{TotalSteps: 100}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.Cell != "gru" || c.Hidden != 32 || c.SeqLen != 40 || c.BurnIn != 20 || c.BatchSize != 16 || c.EpsilonSteps != 50 || c.Gamma != 0.99 {
		t.Errorf("defaults %+v", c)
	}
	for name, bad := range map[string]DQNConfig{
		"steps":   {},
		"cell":    {TotalSteps: 1, Cell: "rnn"},
		"burn-in": {TotalSteps: 1, BurnIn: -1},
		"gamma":   {TotalSteps: 1, Gamma: 2},
		"rate":    {TotalSteps: 1, LearningRate: -1},
		"epsilon": {TotalSteps: 1, EpsilonEnd: 2},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	box, _ := envs.NewPendulum(nil)
	if _, err := TrainDQN(context.Background(), box, DQNConfig{TotalSteps: 10}); err == nil {
		t.Error("a Box action space was accepted")
	}
}

func TestRescaleInverts(t *testing.T) {
	for _, x := range []float64{-1000, -3.5, -1, 0, 0.2, 1, 7, 1e4} {
		if got := unrescale(rescale(x)); math.Abs(got-x) > 1e-9*math.Max(1, math.Abs(x)) {
			t.Errorf("unrescale(rescale(%v)) = %v", x, got)
		}
	}
	if rescale(99) > 10 || rescale(-99) < -10 {
		t.Error("the rescaling does not shrink large values")
	}
}

// The recurrent Q-network learns to answer a cue shown three steps earlier.
func TestTrainDQNRemembersAShortCue(t *testing.T) {
	for _, cell := range []string{"gru", "lstm"} {
		e, _ := envs.NewDelayedCue(3, nil)
		res, err := TrainDQN(context.Background(), e, DQNConfig{TotalSteps: 8000, Cell: cell, Warmup: 200, Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		test, _ := envs.NewDelayedCue(3, nil)
		acc, err := Evaluate(test, res.Policy, 200, 5)
		if err != nil {
			t.Fatal(err)
		}
		if acc < 0.95 || res.Updates == 0 || res.Steps != 8000 || len(res.Returns) != 2000 {
			t.Fatalf("%s: accuracy %.3f, %d updates, %d steps, %d episodes", cell, acc, res.Updates, res.Steps, len(res.Returns))
		}
	}
}

// Windows shorter than the episodes, truncated episodes, a small buffer and no
// rescaling run, and a cancelled context stops the run.
func TestTrainDQNWindowsAndTruncation(t *testing.T) {
	g, err := envs.NewGridGoal(4)
	if err != nil {
		t.Fatal(err)
	}
	res, err := TrainDQN(context.Background(), g, DQNConfig{TotalSteps: 900, SeqLen: 8, BurnIn: 4, BatchSize: 4, BufferEpisodes: 5, Warmup: 60, TargetEvery: 3, NoRescale: true, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	if res.Updates == 0 || math.IsNaN(res.Loss) {
		t.Fatalf("%d updates, loss %v", res.Updates, res.Loss)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TrainDQN(ctx, g, DQNConfig{TotalSteps: 100, Seed: 2}); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %v", err)
	}
}
