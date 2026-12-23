package td3_test

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/td3"
)

// TestTrainingAllocationBudget fails when a TD3 run allocates more per environment
// step than its budget (see the DQN test).
func TestTrainingAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 3000
	// Measured 225 per step on one processor.
	const perStepBudget = 300
	allocs := budget.Mallocs(func() {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := td3.Train(context.Background(), e, td3.Config{TotalSteps: steps, Warmup: 500, Seed: 1}); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("TD3 allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("TD3 allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
