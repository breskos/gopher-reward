package tune

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/internal/gate"
)

// TestToyGate is the first gate of v0.31, declared before the run under
// method 2 of docs/gates.md. TPE (the defaults, one trial at a time) searches
// the toy space of toy_test.go (a log-uniform, a uniform, an integer and a
// choice; the optimum is 1) with 100 trials on each confirmation seed. The
// score is the best value found, the share of the optimum. The gate passes
// when the IQM is at least 0.95 and at least 70 % of the seeds are. Random
// search with the same trials and seeds is reported. On the development seeds
// 1 to 5 TPE reached 0.965 to 0.997, random search 0.576 to 0.963.
func TestToyGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: runs twenty searches, run without -short")
	}
	search := func(s Sampler) ([]float64, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
			st, err := Search(context.Background(), toySpace, toy, Config{Trials: 100, Sampler: s, Seed: seed})
			if err != nil {
				return 0, err
			}
			return st.Best.Value, nil
		})
	}
	tpe, err := search(TPE)
	if err != nil {
		t.Fatal(err)
	}
	random, err := search(Random)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("seeds %v: TPE %.3f, random %.3f (reported)", gate.ConfirmSeeds, tpe, random)
	r, err := gate.Judge(gate.ConfirmSeeds, tpe, gate.Criterion{Name: "share of the toy optimum found by TPE in 100 trials", Threshold: 0.95})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
