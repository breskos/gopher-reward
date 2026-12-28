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

// A full log copies each new transition into the storage of the one it drops:
// the values are the new ones, the caller's slices stay the caller's, earlier
// snapshots keep their values, and costs come and go with the transition.
func TestFullLogReusesTheStorageOfDroppedTransitions(t *testing.T) {
	l, err := NewLog(2)
	if err != nil {
		t.Fatal(err)
	}
	mk := func(v float64, costs []float64) Transition {
		return Transition{State: []float64{v, v}, Action: []float64{v}, NextState: []float64{v + 1, v + 1}, Reward: v, Probability: 1, Costs: costs}
	}
	for _, tr := range []Transition{mk(1, []float64{1, 1}), mk(2, nil)} {
		if err := l.Append(tr); err != nil {
			t.Fatal(err)
		}
	}
	before := l.Snapshot()
	in := mk(3, nil)
	if err := l.Append(in); err != nil {
		t.Fatal(err)
	}
	in.State[0], in.NextState[0], in.Action[0] = 99, 99, 99
	in2 := mk(4, []float64{4, 4})
	if err := l.Append(in2); err != nil {
		t.Fatal(err)
	}
	in2.Costs[0] = 99
	got := l.Snapshot()
	if got[0].State[0] != 3 || got[0].NextState[0] != 4 || got[0].Action[0] != 3 || got[0].Reward != 3 || got[0].Costs != nil {
		t.Fatalf("first transition after the wrap %+v", got[0])
	}
	if got[1].State[0] != 4 || got[1].Costs[0] != 4 {
		t.Fatalf("second transition after the wrap %+v", got[1])
	}
	if before[0].State[0] != 1 || before[0].Costs[0] != 1 || before[1].State[0] != 2 {
		t.Fatalf("an earlier snapshot changed: %+v", before)
	}
}
