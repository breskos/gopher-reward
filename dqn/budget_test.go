package dqn_test

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/budget"
)

// TestTrainingAllocationBudget fails when a DQN run allocates more per environment
// step than its budget. The budget is the measured value with room for the
// variation of the runtime; a regression past it is a change to the hot path.
func TestTrainingAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 5000
	// Measured 12.6 per step on one processor; the budget leaves room for changes
	// that do not touch the hot path.
	const perStepBudget = 20
	allocs := budget.Mallocs(func() {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := dqn.Train(context.Background(), e, dqn.Config{TotalSteps: steps, Warmup: 500, Seed: 1}); err != nil {
			t.Fatal(err)
		}
	})
	if perStep := float64(allocs) / steps; perStep > perStepBudget {
		t.Fatalf("DQN allocates %.1f times per step, budget %d", perStep, perStepBudget)
	} else {
		t.Logf("DQN allocates %.1f times per step, budget %d", perStep, perStepBudget)
	}
}

// TestVariantAllocationBudget is the budget of the trunk-and-head learner: the
// noisy, dueling, distributional variants of Rainbow and its categorical
// version, and a dueling network alone.
func TestVariantAllocationBudget(t *testing.T) {
	if testing.Short() {
		t.Skip("the budget trains a network")
	}
	const steps = 3000
	// Measured 24.5 per step for both Rainbow presets and 20.7 for dueling alone,
	// on one processor (565, 769 and 440 before the learner reused its buffers).
	const perStepBudget = 35
	for name, cfg := range map[string]dqn.Config{
		"Rainbow":            dqn.Rainbow(),
		"RainbowCategorical": dqn.RainbowCategorical(0, 100),
		"dueling":            {Dueling: true},
	} {
		cfg.TotalSteps, cfg.Warmup, cfg.Seed = steps, 500, 1
		allocs := budget.Mallocs(func() {
			e, err := envs.NewCartPole(nil)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := dqn.Train(context.Background(), e, cfg); err != nil {
				t.Fatal(err)
			}
		})
		if perStep := float64(allocs) / steps; perStep > perStepBudget {
			t.Errorf("%s allocates %.1f times per step, budget %d", name, perStep, perStepBudget)
		} else {
			t.Logf("%s allocates %.1f times per step, budget %d", name, perStep, perStepBudget)
		}
	}
}
