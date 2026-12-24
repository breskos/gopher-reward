package pg

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// The gate of TRPO: with fixed seeds, it solves cart-pole (a mean return of at
// least 475 of the 500 steps) and the pendulum (at least −200 with the original
// reward). The pendulum trains on rewards scaled by 0.1, which the tuning
// showed to matter: the value targets of the unscaled rewards are large. The
// seeds of the gate were not used for the tuning.
func TestTRPOSolvesCartPole(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several policies")
	}
	for _, seed := range []uint64{1, 2, 3} {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 100000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		ev, _ := envs.NewCartPole(nil)
		sum, err := eval.Run(context.Background(), ev, Greedy(res.Actor), eval.Config{Episodes: 20, Seed: 100 + seed})
		if err != nil {
			t.Fatal(err)
		}
		if sum.MeanReturn < 475 {
			t.Errorf("seed %d: cart-pole mean return %.1f, want at least 475", seed, sum.MeanReturn)
		}
	}
}

func TestTRPOSolvesPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several policies")
	}
	for _, seed := range []uint64{1, 2, 3} {
		pd, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		scaled, err := env.ScaleReward(pd, 0.1)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), scaled, Config{Method: TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		ev, _ := envs.NewPendulum(nil)
		box := ev.ActionSpace().(space.Box)
		sum, err := eval.Run(context.Background(), ev, Mean(res.Actor, box), eval.Config{Episodes: 20, Seed: 100 + seed})
		if err != nil {
			t.Fatal(err)
		}
		if sum.MeanReturn < -200 {
			t.Errorf("seed %d: pendulum mean return %.1f, want at least -200", seed, sum.MeanReturn)
		}
	}
}

// Every accepted step keeps the mean KL divergence within the trust region.
func TestTRPOKeepsTheStepInTheTrustRegion(t *testing.T) {
	const maxKL = 0.01
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	accepted := 0
	_, err = Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 8192, Rollout: 1024, Seed: 4, MaxKL: maxKL}, func(it Iteration) {
		if it.KL > maxKL+1e-12 {
			t.Errorf("update %d: KL %g exceeds the trust region %g", it.Index, it.KL, maxKL)
		}
		if it.KL > 0 {
			accepted++
		}
	})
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
	if _, err := Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 2048, Rollout: 1024, Seed: 2, ActionMask: mask}, nil); err != nil {
		t.Errorf("TRPO with an action mask: %v", err)
	}
}
