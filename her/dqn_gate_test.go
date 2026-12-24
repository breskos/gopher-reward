package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
)

// The discrete gate: DQN on a 10×10 grid goal (envs.GridGoal) for 5,000 steps,
// with the hook at 4 copies per step and without it. The configuration was fixed
// on the tuning seeds 11 to 13 (with the hook 0.50 to 0.83, without 0.05 to 0.17)
// before this test was written. The gate runs on the seeds 51 to 53. Per seed,
// with the hook the success rate must be at least 0.5 and without it below 0.3.
func TestHERSolvesTheGridGoalWithDQNAndTheHook(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	ctx := context.Background()
	for _, seed := range []uint64{51, 52, 53} {
		rate := map[int]float64{}
		for _, k := range []int{0, 4} {
			e, err := envs.NewGridGoal(10)
			if err != nil {
				t.Fatal(err)
			}
			cfg := dqn.Config{TotalSteps: 5000, Warmup: 1000, BatchSize: 64, Hidden: []int{64, 64}, LearningRate: 1e-3, Seed: seed}
			if k > 0 {
				cfg.Relabel, err = Hook(e, k, seed)
				if err != nil {
					t.Fatal(err)
				}
			}
			res, err := dqn.Train(ctx, e, cfg)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := envs.NewGridGoal(10)
			if err != nil {
				t.Fatal(err)
			}
			rate[k], err = Success(ctx, ev, dqn.Greedy(res.Q), 200, 100+seed)
			if err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("seed %d: DQN success with HER %.2f, without %.2f", seed, rate[4], rate[0])
		if rate[4] < 0.5 || rate[0] >= 0.3 {
			t.Errorf("seed %d: with HER %.2f (want at least 0.5), without %.2f (want below 0.3)", seed, rate[4], rate[0])
		}
	}
}
