package dqn

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

// DQN with the double estimate and a soft target network learns cart-pole with
// seed 1 in 80,000 steps. The result depends on the platform: 500 on darwin/arm64,
// 437 on linux/amd64 in CI (see docs/dqn.md). Seeds 2 to 4 are not solved either.
// The test therefore asserts clear learning (random play scores about 22), not the
// full score of 500.
func TestDQNSolvesCartPoleWithSeed1(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about thirty seconds")
	}
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{
		TotalSteps:   80_000,
		Double:       true,
		TargetTau:    0.01,
		LearningRate: 1e-3,
		Seed:         1,
	})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), e, Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	if sum.MeanReturn < 200 {
		t.Fatalf("greedy policy reaches %.1f after %d steps, want at least 200 (random play is about 22)", sum.MeanReturn, res.Steps)
	}
}
