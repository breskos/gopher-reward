package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/sac"
)

// The same gate as the TD3 one, with SAC: the hook, 4 copies per step, 20,000
// steps, and the seeds 41 to 43. The configuration is the TD3 one, not tuned for
// SAC, and the thresholds are the TD3 ones.
func TestHERSolvesThePointGoalOnlineWithSAC(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	ctx := context.Background()
	for _, seed := range []uint64{41, 42, 43} {
		rate := map[int]float64{}
		for _, k := range []int{0, 4} {
			e, err := envs.NewPointGoal()
			if err != nil {
				t.Fatal(err)
			}
			cfg := sac.Config{TotalSteps: 20000, Seed: seed}
			if k > 0 {
				cfg.Relabel, err = Hook(e, k, seed)
				if err != nil {
					t.Fatal(err)
				}
			}
			res, err := sac.Train(ctx, e, cfg)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := envs.NewPointGoal()
			if err != nil {
				t.Fatal(err)
			}
			rate[k], err = Success(ctx, ev, sac.Deterministic(res), 200, 100+seed)
			if err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("seed %d: SAC success with HER %.2f, without %.2f", seed, rate[4], rate[0])
		if rate[4] < 0.9 || rate[0] >= 0.5 {
			t.Errorf("seed %d: with HER %.2f (want at least 0.9), without %.2f (want below 0.5)", seed, rate[4], rate[0])
		}
	}
}
