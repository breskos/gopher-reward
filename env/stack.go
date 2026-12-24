package env

import (
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

// Stack wraps e so that each observation is the last k observations of e,
// oldest first, concatenated. A policy that sees the stack can act on what it
// saw before, which a policy that sees only the current observation cannot.
// After a reset the history is filled with the first observation.
//
// The observation space of the wrapper is the box of k copies of e's bounds.
// e must have a Box observation space; k must be at least 1.
func Stack(e Env, k int) (Env, error) {
	if e == nil {
		return nil, errors.New("env: Stack needs an environment; pass the one whose observations to stack")
	}
	if k < 1 {
		return nil, fmt.Errorf("env: Stack needs k >= 1, got %d; k is the number of observations to keep, 1 keeps only the latest", k)
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("env: Stack needs a Box observation space, got %T; stacking works on vectors", e.ObservationSpace())
	}
	dim := box.Dim()
	low := make([]float64, 0, k*dim)
	high := make([]float64, 0, k*dim)
	for range k {
		low = append(low, box.Low()...)
		high = append(high, box.High()...)
	}
	stacked, err := space.NewBox(low, high)
	if err != nil {
		return nil, err
	}
	return &stack{inner: e, k: k, dim: dim, space: stacked}, nil
}

type stack struct {
	inner Env
	k     int
	dim   int
	space space.Box
	// hist holds the last k observations, oldest first; nil before the first reset.
	hist []float64
}

func (s *stack) ObservationSpace() space.Space { return s.space }
func (s *stack) ActionSpace() space.Space      { return s.inner.ActionSpace() }

func (s *stack) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := s.inner.Reset(rng)
	if err != nil {
		return nil, err
	}
	if len(obs) != s.dim {
		return nil, fmt.Errorf("env: Stack: observation has %d values, want %d", len(obs), s.dim)
	}
	s.hist = make([]float64, s.k*s.dim)
	for i := range s.k {
		copy(s.hist[i*s.dim:], obs)
	}
	return append([]float64(nil), s.hist...), nil
}

func (s *stack) Step(action []float64) (Step, error) {
	if s.hist == nil {
		return Step{}, errors.New("env: Stack: Step before Reset")
	}
	st, err := s.inner.Step(action)
	if err != nil {
		return st, err
	}
	if len(st.Observation) != s.dim {
		return st, fmt.Errorf("env: Stack: observation has %d values, want %d", len(st.Observation), s.dim)
	}
	copy(s.hist, s.hist[s.dim:])
	copy(s.hist[(s.k-1)*s.dim:], st.Observation)
	st.Observation = append([]float64(nil), s.hist...)
	return st, nil
}
