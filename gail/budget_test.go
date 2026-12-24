package gail

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
	"github.com/breskos/gopher-reward/pg"
)

// TestGAILAllocationBudget fails when a GAIL run allocates more per environment
// step than its budget. Each step records the pair and runs the discriminator on
// top of the policy learner's own allocations.
func TestGAILAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a policy")
	}
	ctx := context.Background()
	demoEnv, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	demos, err := Collect(ctx, demoEnv, func([]float64) []float64 { return []float64{0} }, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	const steps = 20000
	// Measured 18.4 per step on one processor, with rollouts of 512 steps.
	const perStepBudget = 28
	allocs := budget.Mallocs(func() {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Train(ctx, e, demos, Config{
			Policy: pg.Config{Method: pg.TRPO, TotalSteps: steps, Rollout: 512, Seed: 1},
			Seed:   1,
		}, nil); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("GAIL allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("GAIL allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}
