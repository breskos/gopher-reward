package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/td3"
)

// TestHookAllocationBudget fails when the HER hook adds more allocations per
// environment step than its budget. The learner's own allocations are the same
// with and without the hook and are covered by the TD3 budget; this test takes
// the difference, so it measures the hook alone. The hook makes k copies of every
// step at the end of each episode.
func TestHookAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 5000
	run := func(k int) uint64 {
		return budget.Mallocs(func() {
			e, err := envs.NewPointGoal()
			if err != nil {
				t.Fatal(err)
			}
			cfg := td3.Config{TotalSteps: steps, Seed: 1}
			if k > 0 {
				if cfg.Relabel, err = Hook(e, k, 1); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := td3.Train(context.Background(), e, cfg); err != nil {
				t.Fatal(err)
			}
		})
	}
	// Measured 27 per step for k = 4 on one processor, so the budget leaves room
	// for the copies of a few more steps.
	const perStepBudget = 40
	extra := float64(run(4)) - float64(run(0))
	if perStep := extra / steps; perStep > perStepBudget {
		t.Fatalf("the HER hook (k = 4) adds %.1f allocations per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("the HER hook (k = 4) adds %.1f allocations per step, budget %d", perStep, perStepBudget)
	}
}
