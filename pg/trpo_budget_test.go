package pg

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
)

// TestTRPOAllocationBudget fails when a TRPO run allocates more per environment
// step than its budget. The conjugate gradient and the line search allocate per
// update, so the count is per step of a run with a short rollout.
func TestTRPOAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 20000
	// Measured 15.3 per step on one processor, with rollouts of 512 steps.
	const perStepBudget = 23
	allocs := budget.Mallocs(func() {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Train(context.Background(), e, Config{Method: TRPO, TotalSteps: steps, Rollout: 512, Seed: 1}, nil); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("TRPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("TRPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
