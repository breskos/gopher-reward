package dqn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

func okTransition() transition.Transition {
	return transition.Transition{State: []float64{1, 2}, Action: []float64{0}, Reward: 1, NextState: []float64{2, 3}, Probability: 1}
}

func TestNewReplayRejectsBadCapacities(t *testing.T) {
	if _, err := newReplay(0, false, 0); err == nil {
		t.Error("plain buffer of capacity zero accepted")
	}
	if _, err := newReplay(0, true, 0.6); err == nil {
		t.Error("prioritized buffer of capacity zero accepted")
	}
}

func TestCheckTransitionRejectsWhatTheLogRejects(t *testing.T) {
	bad := map[string]transition.Transition{
		"two actions":   {State: []float64{1}, Action: []float64{0, 1}, NextState: []float64{1}},
		"NaN state":     {State: []float64{math.NaN()}, Action: []float64{0}, NextState: []float64{1}},
		"infinite next": {State: []float64{1}, Action: []float64{0}, NextState: []float64{math.Inf(1)}},
		"NaN reward":    {State: []float64{1}, Action: []float64{0}, NextState: []float64{1}, Reward: math.NaN()},
	}
	for name, tr := range bad {
		if err := checkTransition(tr); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if err := checkTransition(okTransition()); err != nil {
		t.Fatalf("valid transition rejected: %v", err)
	}
}

func TestPrioritizedReplayReportsBadInputsAndEmptyTotals(t *testing.T) {
	r, err := newReplay(4, true, 0.6)
	if err != nil {
		t.Fatal(err)
	}
	if err := r.append(transition.Transition{State: []float64{math.NaN()}, Action: []float64{0}, NextState: []float64{1}}); err == nil {
		t.Error("prioritized buffer accepted a NaN state")
	}
	if _, _, _, err := r.sample(rand.New(rand.NewPCG(1, 1)), 2, 0.4); err == nil {
		t.Error("sample from an empty buffer accepted")
	}
	if err := r.append(okTransition()); err != nil {
		t.Fatal(err)
	}
	if err := r.append(okTransition()); err != nil {
		t.Fatal(err)
	}
	if err := r.updatePriorities([]int{99}, []float64{1}); err == nil {
		t.Error("priority of a slot outside the buffer accepted")
	}
	// Force every priority to zero: the total is then zero and sampling must fail.
	for slot := range 4 {
		if err := r.tree.Set(slot, 0); err != nil {
			t.Fatal(err)
		}
	}
	if _, _, _, err := r.sample(rand.New(rand.NewPCG(1, 1)), 2, 0.4); err == nil {
		t.Error("sample with zero total priority accepted")
	}
}

func TestPrioritizedSampleClampsSlotsBeyondTheCount(t *testing.T) {
	r, err := newReplay(4, true, 0.6)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := r.append(okTransition()); err != nil {
			t.Fatal(err)
		}
	}
	// A slot beyond the stored transitions carries all the priority, so the draw
	// lands past the count and is clamped to the last stored slot.
	if err := r.tree.Set(0, 0); err != nil {
		t.Fatal(err)
	}
	if err := r.tree.Set(1, 0); err != nil {
		t.Fatal(err)
	}
	if err := r.tree.Set(3, 5); err != nil {
		t.Fatal(err)
	}
	_, slots, _, err := r.sample(rand.New(rand.NewPCG(2, 2)), 3, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range slots {
		if s >= r.count {
			t.Fatalf("slot %d beyond the %d stored transitions", s, r.count)
		}
	}
}

func TestPlainReplayAppendAndSampleErrors(t *testing.T) {
	r, err := newReplay(4, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	if r.Len() != 0 {
		t.Fatalf("new buffer has %d transitions", r.Len())
	}
	if err := r.append(transition.Transition{State: []float64{math.NaN()}, Action: []float64{0}, NextState: []float64{1}}); err == nil {
		t.Error("plain buffer accepted a NaN state")
	}
	if err := r.updatePriorities([]int{0}, []float64{1}); err != nil {
		t.Errorf("plain buffer priorities: %v", err)
	}
	if _, _, _, err := r.sample(rand.New(rand.NewPCG(1, 1)), 2, 0.4); err == nil {
		t.Error("plain sample from an empty buffer accepted")
	}
}
