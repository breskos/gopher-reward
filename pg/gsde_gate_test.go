package pg

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/space"
)

// pendulumGateScores trains cfg on the pendulum with the reward scaled by 0.1
// on every confirmation seed and returns the return of the mean action over 50
// episodes of the unscaled pendulum.
func pendulumGateScores(cfg Config) ([]float64, error) {
	return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		e, err := env.ScaleReward(p, 0.1)
		if err != nil {
			return 0, err
		}
		c := cfg
		c.Seed = seed
		res, err := Train(context.Background(), e, c, nil)
		if err != nil {
			return 0, err
		}
		test, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), test, Mean(res.Actor, test.ActionSpace().(space.Box)), eval.Config{Episodes: 50, Seed: gateEvalSeed})
		if err != nil {
			return 0, err
		}
		return sum.MeanReturn, nil
	})
}

// TestGSDEGate is the gate of v0.37, declared before the run under method 2
// of docs/gates.md. PPO with state-dependent noise (GSDE, SDEEvery 8, the
// default) and PPO with the default Gaussian train for a million steps on the
// pendulum with the reward scaled by 0.1 (rollouts of 2048) on each
// confirmation seed. The score is the return of the mean action over 50
// episodes. The gate passes when the IQM of gSDE is at least −200 and at least
// 70 % of the seeds are; the default is trained on the same seeds and the gap
// between the two is reported, not judged. The gradient of the noise
// parameters is checked against finite differences in sde_test.go. On the
// development seeds 1 and 2 gSDE reached −176 and −177, the default −161 and
// −170.
func TestGSDEGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies for a million steps each, run without -short")
	}
	cfg := Config{Method: PPO, TotalSteps: 1_000_000, Rollout: 2048}
	base, err := pendulumGateScores(cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.GSDE = true
	sde, err := pendulumGateScores(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("seeds %v: default %v, gSDE %v; medians %.1f and %.1f", gate.ConfirmSeeds, base, sde, gate.Median(base), gate.Median(sde))
	iv, err := gate.Improvement(sde, base)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that gSDE returns more than the default: %.2f [%.2f, %.2f] (reported)", iv.Point, iv.Low, iv.High)
	assertGate(t, sde, gate.Criterion{Name: "pendulum return of PPO with gSDE", Threshold: -200})
}
