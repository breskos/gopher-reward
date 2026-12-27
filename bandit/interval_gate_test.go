package bandit

import (
	"testing"

	"github.com/breskos/gopher-reward/internal/gate"
)

// TestIntervalGate is the gate of v0.33, declared before the run under method 2
// of docs/gates.md. On the pricing task of the tests (a known optimal price),
// the adaptive partition (one leaf at the start, SplitAfter 32, Alpha 4) plays
// 5,000 rounds on each confirmation seed. A fixed grid with as many intervals
// as the adaptive partition has at the end (SplitAfter −1, the same Alpha)
// plays the same rounds with the same seed. The score of a seed is the regret
// of the adaptive partition divided by the grid's; the gate passes when the IQM
// of the ratio is at most 0.99 and at least 70 % of the seeds are at most 0.99.
// On the development seeds 1 to 5 the ratios were 0.06 to 0.09 with Alpha 4;
// with Alpha 1 one seed settled on a poor region (ratio 1.48).
func TestIntervalGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: plays 100,000 rounds, run without -short")
	}
	ratios, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		adaptive, err := NewInterval(IntervalConfig{Low: 0, High: 10, Alpha: 4, Seed: seed})
		if err != nil {
			return 0, err
		}
		ra, err := playPricing(adaptive, 5000, seed)
		if err != nil {
			return 0, err
		}
		grid, err := NewInterval(IntervalConfig{Low: 0, High: 10, Alpha: 4, Leaves: len(adaptive.Leaves()), SplitAfter: -1, Seed: seed})
		if err != nil {
			return 0, err
		}
		rg, err := playPricing(grid, 5000, seed)
		if err != nil {
			return 0, err
		}
		t.Logf("seed %d: adaptive regret %.0f with %d leaves, grid %.0f", seed, ra, len(adaptive.Leaves()), rg)
		return ra / rg, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, ratios, gate.Criterion{Name: "regret of the adaptive partition over the fixed grid's", Threshold: 0.99, AtMost: true})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
