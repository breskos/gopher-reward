package transition_test

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

// logWith returns a log of n distinct transitions.
func logWith(t *testing.T, n int) *transition.Log {
	t.Helper()
	l, err := transition.NewLog(n)
	if err != nil {
		t.Fatal(err)
	}
	for i := range n {
		x := float64(i)
		tr := transition.Transition{
			State: []float64{x, x + 1}, Action: []float64{x / 10}, Reward: 2 * x,
			NextState: []float64{x + 2, x + 3}, Done: i%2 == 0, Probability: 1,
		}
		if err := l.Append(tr); err != nil {
			t.Fatal(err)
		}
	}
	return l
}

// SampleInto draws the same batch as Sample for the same random source, shares no
// memory with the log, and allocates nothing once its batch is large enough.
func TestSampleIntoMatchesSampleAndReusesTheBatch(t *testing.T) {
	l := logWith(t, 50)
	want, err := l.Sample(rand.New(rand.NewPCG(3, 4)), 16)
	if err != nil {
		t.Fatal(err)
	}
	got, err := l.SampleInto(rand.New(rand.NewPCG(3, 4)), nil, 16)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if want[i].Reward != got[i].Reward || want[i].Done != got[i].Done || want[i].Probability != got[i].Probability ||
			!equalSlices(want[i].State, got[i].State) || !equalSlices(want[i].Action, got[i].Action) ||
			!equalSlices(want[i].NextState, got[i].NextState) {
			t.Fatalf("transition %d differs from Sample", i)
		}
	}
	// The batch is a copy: writing to it leaves the log unchanged.
	got[0].State[0] = 1e9
	again, err := l.Sample(rand.New(rand.NewPCG(3, 4)), 16)
	if err != nil {
		t.Fatal(err)
	}
	if again[0].State[0] == 1e9 {
		t.Fatal("writing to the batch changed the log")
	}

	rng := rand.New(rand.NewPCG(5, 6))
	batch, err := l.SampleInto(rng, nil, 16)
	if err != nil {
		t.Fatal(err)
	}
	allocs := testing.AllocsPerRun(50, func() {
		batch, err = l.SampleInto(rng, batch, 16)
		if err != nil {
			t.Fatal(err)
		}
	})
	if allocs != 0 {
		t.Fatalf("SampleInto with a reused batch allocated %v times per call, want 0", allocs)
	}
}

func TestSampleIntoRejectsBadInput(t *testing.T) {
	l := logWith(t, 3)
	rng := rand.New(rand.NewPCG(1, 1))
	if _, err := l.SampleInto(rng, nil, 0); err == nil {
		t.Error("n = 0 was accepted")
	}
	if _, err := l.SampleInto(nil, nil, 1); err == nil {
		t.Error("a nil random source was accepted")
	}
	empty, err := transition.NewLog(4)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := empty.SampleInto(rng, nil, 1); err == nil {
		t.Error("sampling an empty log was accepted")
	}
}

func equalSlices(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
