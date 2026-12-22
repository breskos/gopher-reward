package linalg

import (
	"fmt"
	"math"
)

// State is the serializable state of a Ridge model. A model restored from its
// state continues exactly as the original would.
type State struct {
	D     int       `json:"d"`
	Inv   []float64 `json:"inv"`
	B     []float64 `json:"b"`
	Count int       `json:"count"`
}

// State returns the state of the model.
func (r *Ridge) State() State {
	return State{
		D:     r.d,
		Inv:   append([]float64(nil), r.inv...),
		B:     append([]float64(nil), r.b...),
		Count: r.count,
	}
}

// RestoreRidge returns the model with the given state. It checks the shapes,
// the count and that every value is finite.
func RestoreRidge(s State) (*Ridge, error) {
	if s.D < 1 {
		return nil, fmt.Errorf("linalg: restored model needs at least one feature, got %d", s.D)
	}
	if len(s.Inv) != s.D*s.D || len(s.B) != s.D {
		return nil, fmt.Errorf("linalg: restored model has %d and %d values, want %d and %d", len(s.Inv), len(s.B), s.D*s.D, s.D)
	}
	if s.Count < 0 {
		return nil, fmt.Errorf("linalg: restored count %d is negative", s.Count)
	}
	for _, v := range s.Inv {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("linalg: restored model has a non-finite value")
		}
	}
	for _, v := range s.B {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("linalg: restored model has a non-finite value")
		}
	}
	return &Ridge{
		d:     s.D,
		inv:   append([]float64(nil), s.Inv...),
		b:     append([]float64(nil), s.B...),
		theta: make([]float64, s.D),
		tmp:   make([]float64, s.D),
		dirty: true,
		count: s.Count,
	}, nil
}
