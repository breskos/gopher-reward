package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/td3"
)

// The online configuration (TD3 with the HER hook, 4 copies per step and 20,000
// steps) was fixed on the tuning seeds 11 to 13. The gate runs on the seeds 41
// to 43, which no run used before. The thresholds were fixed before the gate:
// solved means a success rate of at least 0.9 with the hook; not solved without
// it means below 0.5.
func TestHERSolvesThePointGoalOnlineWithTheHook(t *testing.T) {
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
			cfg := td3.Config{TotalSteps: 20000, Seed: seed}
			if k > 0 {
				cfg.Relabel, err = Hook(e, k, seed)
				if err != nil {
					t.Fatal(err)
				}
			}
			res, err := td3.Train(ctx, e, cfg)
			if err != nil {
				t.Fatal(err)
			}
			ev, err := envs.NewPointGoal()
			if err != nil {
				t.Fatal(err)
			}
			rate[k], err = Success(ctx, ev, td3.Deterministic(res), 200, 100+seed)
			if err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("seed %d: online success with HER %.2f, without %.2f", seed, rate[4], rate[0])
		if rate[4] < 0.9 || rate[0] >= 0.5 {
			t.Errorf("seed %d: with HER %.2f (want at least 0.9), without %.2f (want below 0.5)", seed, rate[4], rate[0])
		}
	}
}
