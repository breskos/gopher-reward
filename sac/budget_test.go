package sac_test

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/sac"
)

// TestTrainingAllocationBudget fails when a SAC run allocates more per environment
// step than its budget (see the DQN test).
func TestTrainingAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 3000
	// Measured 236 per step on one processor.
	const perStepBudget = 320
	allocs := budget.Mallocs(func() {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := sac.Train(context.Background(), e, sac.Config{TotalSteps: steps, Warmup: 500, Seed: 1}); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("SAC allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("SAC allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
