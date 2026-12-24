package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
)

// TestDQNHookAllocationBudget fails when the hook adds more allocations per
// environment step to DQN than its budget. As in the TD3 budget, the difference
// with and without the hook is measured, so the learner's own allocations drop out.
func TestDQNHookAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 5000
	run := func(k int) uint64 {
		return budget.Mallocs(func() {
			e, err := envs.NewGridGoal(10)
			if err != nil {
				t.Fatal(err)
			}
			cfg := dqn.Config{TotalSteps: steps, Warmup: 1000, BatchSize: 64, Hidden: []int{64, 64}, Seed: 1}
			if k > 0 {
				if cfg.Relabel, err = Hook(e, k, 1); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := dqn.Train(context.Background(), e, cfg); err != nil {
				t.Fatal(err)
			}
		})
	}
	// The hook copies every step's state and next state, and a copy per goal.
	const perStepBudget = 40
	extra := float64(run(4)) - float64(run(0))
	perStep := extra / steps
	if perStep > perStepBudget {
		t.Fatalf("the HER hook (k = 4) adds %.1f allocations per step to DQN, budget %d", perStep, perStepBudget)
	}
	t.Logf("the HER hook (k = 4) adds %.1f allocations per step to DQN, budget %d", perStep, perStepBudget)
}
