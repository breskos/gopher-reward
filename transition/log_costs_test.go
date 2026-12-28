package transition

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The costs of a transition are copied on the way in and out, sampled with the
// transition, and must be finite.
func TestLogKeepsTheCostsOfATransition(t *testing.T) {
	l, err := NewLog(4)
	if err != nil {
		t.Fatal(err)
	}
	costs := []float64{1, 2}
	if err := l.Append(Transition{State: []float64{0}, Action: []float64{0}, NextState: []float64{1}, Probability: 1, Cost: 1, Costs: costs}); err != nil {
		t.Fatal(err)
	}
	if err := l.Append(Transition{State: []float64{0}, Action: []float64{0}, NextState: []float64{1}, Probability: 1}); err != nil {
		t.Fatal(err)
	}
	costs[0] = 99
	snap := l.Snapshot()
	if snap[0].Costs[0] != 1 || snap[1].Costs != nil {
		t.Fatalf("stored costs %v and %v", snap[0].Costs, snap[1].Costs)
	}
	snap[0].Costs[1] = 99
	rng := rand.New(rand.NewPCG(1, 2))
	var buf []Transition
	for range 20 {
		if buf, err = l.SampleInto(rng, buf, 3); err != nil {
			t.Fatal(err)
		}
		for _, tr := range buf {
			if tr.Costs != nil && (tr.Costs[0] != 1 || tr.Costs[1] != 2) {
				t.Fatalf("sampled costs %v", tr.Costs)
			}
			if tr.Costs != nil {
				tr.Costs[0] = 50 // the batch shares no memory with the log
			}
		}
	}
	if got := l.Snapshot()[0].Costs; got[0] != 1 || got[1] != 2 {
		t.Fatalf("the log's costs changed to %v", got)
	}
	err = l.Append(Transition{State: []float64{0}, Action: []float64{0}, NextState: []float64{1}, Probability: 1, Costs: []float64{math.NaN()}})
	if err == nil {
		t.Fatal("a NaN cost was accepted")
	}
}
