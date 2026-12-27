package pg

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// Every accepted step keeps the mean KL divergence within the trust region.
func TestTRPOKeepsTheStepInTheTrustRegion(t *testing.T) {
	const maxKL = 0.01
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	accepted := 0
	check := func(it Iteration) {
		if it.KL > maxKL+1e-12 {
			t.Errorf("update %d: KL %g exceeds the trust region %g", it.Index, it.KL, maxKL)
		}
		if it.KL > 0 {
			accepted++
		}
	}
	_, err = Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 8192, Rollout: 1024, Seed: 4, MaxKL: maxKL, Progress: check})
	if err != nil {
		t.Fatal(err)
	}
	if accepted == 0 {
		t.Error("no step was accepted")
	}
}

// TRPO accepts an action mask like the other policy-gradient methods, and its
// settings are checked.
func TestTRPOConfiguration(t *testing.T) {
	if got := TRPO.String(); got != "trpo" {
		t.Errorf("String() = %q, want trpo", got)
	}
	for _, bad := range []float64{-1, math.Inf(1)} {
		if _, err := (Config{Method: TRPO, TotalSteps: 10, MaxKL: bad}).withDefaults(); err == nil {
			t.Errorf("MaxKL %v accepted", bad)
		}
	}
	c, err := (Config{Method: TRPO, TotalSteps: 10}).withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.MaxKL != 0.01 || c.Rollout != 1024 {
		t.Errorf("defaults MaxKL %g Rollout %d, want 0.01 and 1024", c.MaxKL, c.Rollout)
	}

	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	mask := func(obs []float64) []bool { return []bool{true, true} }
	if _, err := Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 2048, Rollout: 1024, Seed: 2, ActionMask: mask}); err != nil {
		t.Errorf("TRPO with an action mask: %v", err)
	}
}
