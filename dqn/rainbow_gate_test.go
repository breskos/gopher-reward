package dqn

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

// Gate settings, fixed before the first run. The Rainbow preset is trained for
// 80,000 steps, the budget of the single-variant cart-pole test; the greedy policy
// is then scored on 100 episodes. The gate asks for a mean of at least 400 (of 500)
// on seeds 1 to 3. Random play scores about 22.
const (
	rainbowSteps = 80_000
	rainbowScore = 400.0
)

// TestRainbowSolvesCartPole trains the Rainbow preset on cart-pole on seeds 1 to
// 3. It is skipped under -short; each seed takes minutes.
func TestRainbowSolvesCartPole(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains three Rainbow policies, run without -short")
	}
	for seed := uint64(1); seed <= 3; seed++ {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		cfg := Rainbow()
		cfg.TotalSteps, cfg.Seed = rainbowSteps, seed
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), e, Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("seed %d: greedy mean %.1f over 100 episodes after %d steps", seed, sum.MeanReturn, res.Steps)
		if sum.MeanReturn < rainbowScore {
			t.Errorf("seed %d: greedy mean %.1f is below %.0f", seed, sum.MeanReturn, rainbowScore)
		}
	}
}
