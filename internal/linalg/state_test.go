package linalg

import (
	"math"
	"testing"
)

func TestRidgeStateRoundTrip(t *testing.T) {
	r, err := NewRidge(2, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 20 {
		if err := r.Update([]float64{1, float64(i)}, float64(2*i)); err != nil {
			t.Fatal(err)
		}
	}
	back, err := RestoreRidge(r.State())
	if err != nil {
		t.Fatal(err)
	}
	if back.Count() != r.Count() {
		t.Fatalf("count %d, want %d", back.Count(), r.Count())
	}
	x := []float64{1, 3}
	want, _ := r.Predict(x)
	got, _ := back.Predict(x)
	if math.Abs(want-got) > 1e-12 {
		t.Fatalf("prediction %v, want %v", got, want)
	}
	// Both continue to learn the same way.
	if err := r.Update(x, 5); err != nil {
		t.Fatal(err)
	}
	if err := back.Update(x, 5); err != nil {
		t.Fatal(err)
	}
	want, _ = r.Predict(x)
	got, _ = back.Predict(x)
	if math.Abs(want-got) > 1e-12 {
		t.Fatalf("after update %v, want %v", got, want)
	}
}

func TestRestoreRidgeRejectsBadState(t *testing.T) {
	bad := map[string]State{
		"no features":   {D: 0},
		"short inverse": {D: 2, Inv: []float64{1}, B: []float64{0, 0}},
		"short b":       {D: 2, Inv: []float64{1, 0, 0, 1}, B: []float64{0}},
		"negative":      {D: 1, Inv: []float64{1}, B: []float64{0}, Count: -1},
		"nan":           {D: 1, Inv: []float64{math.NaN()}, B: []float64{0}},
		"inf in b":      {D: 1, Inv: []float64{1}, B: []float64{math.Inf(1)}},
	}
	for name, s := range bad {
		if _, err := RestoreRidge(s); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
