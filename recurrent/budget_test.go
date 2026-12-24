package recurrent_test

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/recurrent"
)

// TestTrainingAllocationBudget fails when a recurrent PPO run allocates more per
// environment step than its budget (see the DQN test). Its caches hold the states
// of an episode for back-propagation through time, so it allocates by design; the
// budget keeps that in check.
func TestTrainingAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 20000
	// Measured on one processor; see the value in docs/performance.md.
	const perStepBudget = 50
	allocs := budget.Mallocs(func() {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := recurrent.Train(context.Background(), e, recurrent.Config{TotalSteps: steps, Seed: 1}); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("recurrent PPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("recurrent PPO allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
