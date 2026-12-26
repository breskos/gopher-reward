package agent

import (
	"testing"

	"github.com/breskos/gopher-reward/internal/budget"
)

// TestActAllocationBudget fails when a decision with its reward allocates more
// than its budget. Measured 8.9 objects per Act and Reward on one processor,
// the same before and after the counters of Stats were added (the counters
// allocate nothing); the budget leaves room for the runtime.
func TestActAllocationBudget(t *testing.T) {
	const n = 2000
	const perDecisionBudget = 15
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), LogSize: 4 * n})
	x := []float64{1}
	allocs := budget.Mallocs(func() {
		for range n {
			d, err := a.Act(x)
			if err != nil {
				t.Fatal(err)
			}
			if err := a.Reward(d.ID, 1); err != nil {
				t.Fatal(err)
			}
		}
	})
	per := float64(allocs) / n
	t.Logf("Act and Reward allocate %.1f times per decision, budget %d", per, perDecisionBudget)
	if per > perDecisionBudget {
		t.Fatalf("Act and Reward allocate %.1f times per decision, budget %d", per, perDecisionBudget)
	}
}
