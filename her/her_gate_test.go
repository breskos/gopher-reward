package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/td3"
)

// The point-goal environment (tolerance 0.05) and the offline TD3 budget were
// fixed on the tuning seeds 11 to 13, where a random policy succeeds in at most
// 1 % of the episodes. The gate seeds 1 to 3 were not used for tuning. The
// thresholds were fixed before the gate ran: solved means a success rate of at
// least 0.9 with HER; not solved without it means below 0.5.
func TestHERSolvesThePointGoalOnlyWithRelabelling(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	ctx := context.Background()
	for _, seed := range []uint64{1, 2, 3} {
		e, err := envs.NewPointGoal()
		if err != nil {
			t.Fatal(err)
		}
		eps, err := Collect(ctx, e, nil, 2000, seed)
		if err != nil {
			t.Fatal(err)
		}
		box := e.ActionSpace().(space.Box)
		rate := map[int]float64{}
		for _, k := range []int{0, 4} {
			data, err := Relabel(eps, e, k, seed)
			if err != nil {
				t.Fatal(err)
			}
			res, err := td3.TrainOffline(ctx, data, box, td3.Config{TotalSteps: 20000, Seed: seed})
			if err != nil {
				t.Fatal(err)
			}
			rate[k], err = Success(ctx, e, td3.Deterministic(res), 200, 100+seed)
			if err != nil {
				t.Fatal(err)
			}
		}
		t.Logf("seed %d: success with HER %.2f, without %.2f", seed, rate[4], rate[0])
		if rate[4] < 0.9 || rate[0] >= 0.5 {
			t.Errorf("seed %d: with HER %.2f (want at least 0.9), without %.2f (want below 0.5)", seed, rate[4], rate[0])
		}
	}
}
