package ars

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/internal/budget"
)

// TestARSAllocationBudget fails when a run allocates more per environment step
// than its budget. Every step normalizes the observation and runs the network.
func TestARSAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget runs an optimization")
	}
	var steps int
	// Measured 4.3 per step on one processor, with 4 directions and 50-step episodes.
	const perStepBudget = 7
	allocs := budget.Mallocs(func() {
		res, err := Train(context.Background(), pendulums(t, 1), Config{Iterations: 5, Directions: 4, Hidden: []int{8}, MaxEpisodeSteps: 50, Seed: 1}, nil)
		if err != nil {
			t.Fatal(err)
		}
		steps = res.Steps
	})
	if perStep := float64(allocs) / float64(steps); perStep > perStepBudget {
		t.Fatalf("ARS allocates %.2f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("ARS allocates %.2f times per step, budget %d", perStep, perStepBudget)
	}
}
