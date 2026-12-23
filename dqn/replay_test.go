package dqn

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

func tr(s float64) transition.Transition {
	return transition.Transition{State: []float64{s}, Action: []float64{0}, NextState: []float64{s + 1}, Reward: s, Probability: 1}
}

func TestUniformReplayMatchesTheLog(t *testing.T) {
	r, err := newReplay(10, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 5 {
		if err := r.append(tr(float64(i))); err != nil {
			t.Fatal(err)
		}
	}
	batch, slots, w, err := r.sample(rand.New(rand.NewPCG(1, 1)), 4, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	if len(batch) != 4 || slots != nil {
		t.Fatalf("batch %d slots %v", len(batch), slots)
	}
	for _, v := range w {
		if v != 1 {
			t.Fatalf("uniform weight %v, want 1", v)
		}
	}
	if err := r.updatePriorities(nil, nil); err != nil {
		t.Fatal(err)
	}
}

func TestPrioritizedReplayFavoursLargeErrors(t *testing.T) {
	r, err := newReplay(4, true, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if err := r.append(tr(float64(i))); err != nil {
			t.Fatal(err)
		}
	}
	// Slot 2 has the error 9, the others 1: with alpha 1 it is drawn with
	// probability 9/12 = 0.75.
	if err := r.updatePriorities([]int{0, 1, 2, 3}, []float64{1, 1, 9, 1}); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	counts := map[float64]int{}
	const draws = 40000
	for range draws / 4 {
		batch, _, _, err := r.sample(rng, 4, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, b := range batch {
			counts[b.Reward]++
		}
	}
	frac := float64(counts[2]) / draws
	if math.Abs(frac-0.75) > 0.02 {
		t.Fatalf("slot 2 drawn with frequency %v, want 0.75", frac)
	}
}

func TestPrioritizedWeightsAreNormalizedToOne(t *testing.T) {
	r, _ := newReplay(8, true, 0.6)
	for i := range 8 {
		_ = r.append(tr(float64(i)))
	}
	_ = r.updatePriorities([]int{0, 1, 2, 3, 4, 5, 6, 7}, []float64{0, 0.5, 1, 2, 4, 0, 0, 1})
	_, _, w, err := r.sample(rand.New(rand.NewPCG(5, 6)), 6, 0.4)
	if err != nil {
		t.Fatal(err)
	}
	maxW := 0.0
	for _, v := range w {
		if v <= 0 || v > 1+1e-12 || math.IsNaN(v) {
			t.Fatalf("weight %v outside (0, 1]", v)
		}
		maxW = math.Max(maxW, v)
	}
	if math.Abs(maxW-1) > 1e-12 {
		t.Fatalf("largest weight %v, want 1", maxW)
	}
}

func TestPrioritizedReplayRejectsBadTransitions(t *testing.T) {
	r, _ := newReplay(4, true, 0.6)
	bad := tr(0)
	bad.Reward = math.NaN()
	if r.append(bad) == nil {
		t.Fatal("NaN reward accepted")
	}
	twoActions := tr(0)
	twoActions.Action = []float64{0, 1}
	if r.append(twoActions) == nil {
		t.Fatal("two actions accepted")
	}
	if _, _, _, err := r.sample(rand.New(rand.NewPCG(1, 1)), 2, 1); err == nil {
		t.Fatal("sampling an empty buffer accepted")
	}
}

func TestPriorityBetaAnneals(t *testing.T) {
	c := Config{Prioritized: true, PriorityBeta: 0.4, TotalSteps: 1000}
	if got := c.priorityBeta(0); got != 0.4 {
		t.Fatalf("beta at 0 = %v", got)
	}
	if got := c.priorityBeta(500); math.Abs(got-0.7) > 1e-12 {
		t.Fatalf("beta at half = %v, want 0.7", got)
	}
	if got := c.priorityBeta(2000); got != 1 {
		t.Fatalf("beta after the end = %v, want 1", got)
	}
}
