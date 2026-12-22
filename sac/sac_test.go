package sac

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

func TestConfigDefaultsAndChecks(t *testing.T) {
	c, err := Config{TotalSteps: 10}.withDefaults(2)
	if err != nil {
		t.Fatal(err)
	}
	if c.Gamma != 0.99 || c.Tau != 0.005 || c.BatchSize != 128 || c.TargetEntropy != -2 || c.Warmup != 1000 {
		t.Errorf("defaults = %+v", c)
	}
	bad := map[string]Config{
		"no steps":    {},
		"gamma high":  {TotalSteps: 1, Gamma: 2},
		"tau zero ok": {TotalSteps: 1, Tau: 1.5},
		"lr negative": {TotalSteps: 1, LearningRate: -1},
		"batch big":   {TotalSteps: 1, BufferSize: 10, BatchSize: 64},
		"alpha neg":   {TotalSteps: 1, Alpha: -1},
	}
	for name, cfg := range bad {
		if _, err := cfg.withDefaults(1); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestTrainRejectsDiscreteActions(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	if _, err := Train(context.Background(), e, Config{TotalSteps: 10}); err == nil {
		t.Fatal("a discrete action space was accepted")
	}
}

func TestTrainStopsOnCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	e, _ := envs.NewPendulum(nil)
	_, err := Train(ctx, e, Config{TotalSteps: 100})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

// The same seed gives the same training run and the same policy.
func TestTrainIsReproducible(t *testing.T) {
	cfg := Config{TotalSteps: 1500, Warmup: 200, BatchSize: 32, BufferSize: 1000, Hidden: []int{16}, Seed: 5}
	e1, _ := envs.NewPendulum(nil)
	a, err := Train(context.Background(), e1, cfg)
	if err != nil {
		t.Fatal(err)
	}
	e2, _ := envs.NewPendulum(nil)
	b, err := Train(context.Background(), e2, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.Updates != b.Updates || len(a.Returns) != len(b.Returns) || a.Alpha != b.Alpha {
		t.Fatalf("runs differ: updates %d/%d, episodes %d/%d, alpha %v/%v", a.Updates, b.Updates, len(a.Returns), len(b.Returns), a.Alpha, b.Alpha)
	}
	x := []float64{0.3, 0.9, -0.5}
	if pa, pb := Deterministic(a)(x), Deterministic(b)(x); pa[0] != pb[0] {
		t.Fatalf("policies differ: %v and %v", pa, pb)
	}
}

// A fixed temperature stays where it was set.
func TestFixedAlphaStaysFixed(t *testing.T) {
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 600, Warmup: 100, BatchSize: 32, Hidden: []int{16}, Alpha: 0.2, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(res.Alpha-0.2) > 1e-12 {
		t.Fatalf("alpha = %v, want 0.2", res.Alpha)
	}
	if res.Updates == 0 {
		t.Fatal("no updates ran")
	}
}

// The deterministic policy stays inside the action box.
func TestDeterministicStaysInBox(t *testing.T) {
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 300, Warmup: 100, BatchSize: 32, Hidden: []int{8}, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	act := Deterministic(res)
	for _, x := range [][]float64{{1, 0, 0}, {-1, 0, 8}, {0, 1, -8}} {
		a := act(x)
		if a[0] < -2 || a[0] > 2 {
			t.Fatalf("action %v outside [-2, 2]", a)
		}
	}
}

// SAC learns the pendulum: the deterministic policy keeps the rod up far better
// than random play (about −1200 per episode). With seed 1 it reaches about −177
// after 15,000 steps; the threshold is well below that.
func TestSACSwingsUpPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 15000, Warmup: 1000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	if sum.MeanReturn < -300 {
		t.Fatalf("mean return %.1f after %d steps, want at least -300", sum.MeanReturn, res.Steps)
	}
}
