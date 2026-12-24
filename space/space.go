package space

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
)

// ErrNotInSpace is returned when a value is not part of a space.
var ErrNotInSpace = errors.New("space: value is not in the space")

// Space is the set of values an observation or an action can take.
type Space interface {
	// Dim is the length of a value of the space.
	Dim() int
	// Width is the length of the vector a network sees for a value.
	Width() int
	// Contains reports whether x is a value of the space.
	Contains(x []float64) bool
	// Sample draws a random value of the space with rng.
	Sample(rng *rand.Rand) []float64
	// Encode returns the vector a network sees for x. It returns an error
	// wrapping ErrNotInSpace if x is not a value of the space.
	Encode(x []float64) ([]float64, error)
}

var (
	_ Space = Discrete{}
	_ Space = Box{}
)

// Discrete is the set {0, 1, …, n-1}, for example the actions of a game with
// n buttons. Its values are slices of length one.
type Discrete struct {
	n int
}

// NewDiscrete returns the space {0, …, n-1}. It returns an error if n < 1.
func NewDiscrete(n int) (Discrete, error) {
	if n < 1 {
		return Discrete{}, fmt.Errorf("space: Discrete needs n >= 1, got %d; n is the number of choices", n)
	}
	return Discrete{n: n}, nil
}

// N returns the number of values.
func (d Discrete) N() int { return d.n }

// Dim returns 1: a discrete value is the index in a slice of length one.
func (d Discrete) Dim() int { return 1 }

// Width returns N: the one-hot vector a network sees has one element per value.
func (d Discrete) Width() int { return d.n }

// Contains reports whether x holds one integer in [0, N).
func (d Discrete) Contains(x []float64) bool {
	if len(x) != 1 {
		return false
	}
	v := x[0]
	return v >= 0 && v < float64(d.n) && v == math.Trunc(v)
}

// Sample returns a uniformly random index as a slice of length one.
func (d Discrete) Sample(rng *rand.Rand) []float64 {
	return []float64{float64(rng.IntN(d.n))}
}

// Encode returns the one-hot vector of x.
func (d Discrete) Encode(x []float64) ([]float64, error) {
	if !d.Contains(x) {
		return nil, fmt.Errorf("%w: %v in Discrete(%d)", ErrNotInSpace, x, d.n)
	}
	out := make([]float64, d.n)
	out[int(x[0])] = 1
	return out, nil
}

// Box is a bounded interval for every element: low[i] <= x[i] <= high[i].
type Box struct {
	low, high []float64
}

// NewBox returns the box with the given bounds. Both slices must have the same
// non-zero length, every bound must be finite and low[i] <= high[i]. The
// slices are copied.
func NewBox(low, high []float64) (Box, error) {
	if len(low) == 0 {
		return Box{}, errors.New("space: Box needs at least one element; a Box has one low and one high bound per dimension")
	}
	if len(low) != len(high) {
		return Box{}, fmt.Errorf("space: Box bounds differ in length: %d and %d; low and high need one entry per dimension", len(low), len(high))
	}
	for i := range low {
		l, h := low[i], high[i]
		if !finite(l) || !finite(h) || math.IsInf(h-l, 0) {
			return Box{}, fmt.Errorf("space: Box bound %d is not finite: [%v, %v]; use finite bounds, the action and observation ranges are scaled to them", i, l, h)
		}
		if l > h {
			return Box{}, fmt.Errorf("space: Box bound %d has low %v above high %v; swap them", i, l, h)
		}
	}
	return Box{low: slices.Clone(low), high: slices.Clone(high)}, nil
}

// Low returns a copy of the lower bounds.
func (b Box) Low() []float64 { return slices.Clone(b.low) }

// High returns a copy of the upper bounds.
func (b Box) High() []float64 { return slices.Clone(b.high) }

// Dim returns the number of elements.
func (b Box) Dim() int { return len(b.low) }

// Width equals Dim: a box is passed to a network as it is.
func (b Box) Width() int { return len(b.low) }

// Contains reports whether x has the length of the box and lies within its
// bounds. NaN is never contained.
func (b Box) Contains(x []float64) bool {
	if len(b.low) == 0 || len(x) != len(b.low) {
		return false
	}
	for i, v := range x {
		if !(v >= b.low[i] && v <= b.high[i]) {
			return false
		}
	}
	return true
}

// Sample returns a value drawn uniformly from the box.
func (b Box) Sample(rng *rand.Rand) []float64 {
	out := make([]float64, len(b.low))
	for i := range out {
		v := b.low[i] + rng.Float64()*(b.high[i]-b.low[i])
		out[i] = min(max(v, b.low[i]), b.high[i])
	}
	return out
}

// Encode returns a copy of x.
func (b Box) Encode(x []float64) ([]float64, error) {
	if !b.Contains(x) {
		return nil, fmt.Errorf("%w: %v in Box of dimension %d", ErrNotInSpace, x, len(b.low))
	}
	return slices.Clone(x), nil
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
