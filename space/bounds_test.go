package space

import (
	"math"
	"testing"
)

func TestNewBoxRejectsNilAndInfiniteBounds(t *testing.T) {
	if _, err := NewBox([]float64{0}, []float64{math.Inf(1)}); err == nil {
		t.Error("infinite high bound accepted")
	}
	if _, err := NewBox([]float64{math.Inf(-1)}, []float64{0}); err == nil {
		t.Error("infinite low bound accepted")
	}
	if _, err := NewBox([]float64{0}, []float64{math.NaN()}); err == nil {
		t.Error("NaN high bound accepted")
	}
}

func TestNewBoxKeepsOrderOfElements(t *testing.T) {
	b, err := NewBox([]float64{-3, 0, 1}, []float64{3, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := b.Low(); got[0] != -3 || got[2] != 1 || b.Dim() != 3 {
		t.Fatalf("Low = %v, Dim = %d", got, b.Dim())
	}
	if got := b.High(); got[0] != 3 || got[1] != 0 {
		t.Fatalf("High = %v", got)
	}
}
