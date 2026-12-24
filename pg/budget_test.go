package pg_test

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/pg"
)

// TestTrainingAllocationBudget fails when a PPO run allocates more per environment
// step than its budget (see the DQN test).
func TestTrainingAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 20000
	// Measured 12 per step on one processor.
	const perStepBudget = 20
	allocs := budget.Mallocs(func() {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := pg.Train(context.Background(), e, pg.Config{Method: pg.PPO, TotalSteps: steps, Seed: 1}, nil); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("PPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("PPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
