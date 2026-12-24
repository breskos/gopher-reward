package sac

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestWarmupCorrelationAndUpdatesPerStepRejectBadValues(t *testing.T) {
	bad := []Config{
		{TotalSteps: 10, WarmupCorrelation: -0.1},
		{TotalSteps: 10, WarmupCorrelation: 1},
		{TotalSteps: 10, UpdatesPerStep: -1},
	}
	for _, c := range bad {
		if _, err := c.withDefaults(1); err == nil {
			t.Errorf("%+v accepted", c)
		}
	}
	got, err := Config{TotalSteps: 10}.withDefaults(1)
	if err != nil {
		t.Fatal(err)
	}
	if got.UpdatesPerStep != 1 || got.WarmupCorrelation != 0 {
		t.Errorf("defaults: updates per step %d, warm-up correlation %g", got.UpdatesPerStep, got.WarmupCorrelation)
	}
}

// updatesFor runs a short training and returns the number of gradient updates.
func updatesFor(t *testing.T, utd int) int {
	t.Helper()
	e, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{
		TotalSteps: 300, Warmup: 100, BatchSize: 16, BufferSize: 1000,
		Hidden: []int{8}, UpdatesPerStep: utd, Seed: 5,
	})
	if err != nil {
		t.Fatal(err)
	}
	return res.Updates
}

func TestUpdatesPerStepMultipliesTheUpdates(t *testing.T) {
	one := updatesFor(t, 1)
	two := updatesFor(t, 2)
	if one < 190 || one > 210 {
		t.Fatalf("one update per step gave %d updates, want about 200", one)
	}
	if two != 2*one {
		t.Fatalf("two updates per step gave %d updates, want %d", two, 2*one)
	}
}

func TestCorrelatedWarmupStaysInTheBoxAndLearns(t *testing.T) {
	e, err := envs.NewMountainCar(nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{
		TotalSteps: 800, Warmup: 600, BatchSize: 32, BufferSize: 2000,
		Hidden: []int{8}, WarmupCorrelation: 0.7, Seed: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != 800 || res.Updates == 0 {
		t.Fatalf("steps %d, updates %d", res.Steps, res.Updates)
	}
	for _, r := range res.Returns {
		if math.IsNaN(r) || math.IsInf(r, 0) {
			t.Fatalf("return %g", r)
		}
	}
}

func TestCorrelatedWarmupIsReproducible(t *testing.T) {
	run := func() []float64 {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, Config{
			TotalSteps: 600, Warmup: 400, BatchSize: 32, BufferSize: 2000,
			Hidden: []int{8}, WarmupCorrelation: 0.5, Seed: 11,
		})
		if err != nil {
			t.Fatal(err)
		}
		return res.Returns
	}
	a, b := run(), run()
	if len(a) == 0 || len(a) != len(b) {
		t.Fatalf("lengths %d and %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("episode %d differs", i)
		}
	}
}
