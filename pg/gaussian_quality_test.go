package pg

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// The pendulum has rewards down to −16 a step, so the policy learns only with
// the reward scaled down: unscaled, PPO stays at the random level (about −1200).
// With the scale 0.1 and a million steps PPO reaches about −150 on seed 1 and
// about −180 on seed 2, the level of SAC in v0.7.
func TestPPOGaussianSolvesThePendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a million steps")
	}
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.ScaleReward(p, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{Method: PPO, TotalSteps: 1_000_000, Seed: 1, Rollout: 2048}, nil)
	if err != nil {
		t.Fatal(err)
	}
	test, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), test, Mean(res.Actor, test.ActionSpace().(space.Box)), eval.Config{Episodes: 20, Seed: 99})
	if err != nil {
		t.Fatal(err)
	}
	if sum.MeanReturn < -400 {
		t.Fatalf("mean return %.1f, want above −400 (random play about −1200)", sum.MeanReturn)
	}
}

func TestGaussianPolicyStaysInsideTheBounds(t *testing.T) {
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.ScaleReward(p, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{Method: PPO, TotalSteps: 4096, Seed: 3, Rollout: 512}, nil)
	if err != nil {
		t.Fatal(err)
	}
	box := p.ActionSpace().(space.Box)
	pol := Mean(res.Actor, box)
	for _, obs := range [][]float64{{1, 0, 0}, {-1, 0, 0.5}, {0, 1, -1}} {
		if a := pol(obs); !box.Contains(a) {
			t.Fatalf("mean action %v outside the bounds", a)
		}
	}
}
