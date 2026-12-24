package ars

import (
	"context"
	"math"
	"testing"
)

func TestMinSpreadMustBeFiniteAndNotNegative(t *testing.T) {
	for _, v := range []float64{-1, math.Inf(1), math.NaN()} {
		_, err := Train(context.Background(), pendulums(t, 1), Config{Iterations: 1, MinSpread: v}, nil)
		if err == nil {
			t.Errorf("MinSpread %v: no error", v)
		}
	}
}

// A run with a floor on the spread completes and reports every iteration.
func TestMinSpreadRunsWithAFloor(t *testing.T) {
	if _, err := Train(context.Background(), pendulums(t, 2), Config{Iterations: 2, Hidden: []int{4}, MinSpread: 50, Seed: 1}, nil); err != nil {
		t.Fatal(err)
	}
}
