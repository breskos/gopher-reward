// Package sumtree keeps non-negative priorities in a binary tree of sums, so
// that a priority can be changed and an item drawn with probability proportional
// to its priority in O(log n) time. It is the index behind prioritized replay.
package sumtree

import (
	"errors"
	"fmt"
	"math"
)

// Tree holds n priorities. The zero value is not usable; use New.
type Tree struct {
	n    int
	size int       // number of leaves rounded up to a power of two
	sum  []float64 // sum[1] is the total; leaves are sum[size : size+n]
}

// New returns a tree of n priorities, all zero.
func New(n int) (*Tree, error) {
	if n < 1 {
		return nil, errors.New("sumtree: n must be positive")
	}
	size := 1
	for size < n {
		size *= 2
	}
	return &Tree{n: n, size: size, sum: make([]float64, 2*size)}, nil
}

// Len returns the number of priorities.
func (t *Tree) Len() int { return t.n }

// Total returns the sum of all priorities.
func (t *Tree) Total() float64 { return t.sum[1] }

// Get returns priority i.
func (t *Tree) Get(i int) float64 { return t.sum[t.size+i] }

// Set changes priority i. It rejects negative and non-finite values.
func (t *Tree) Set(i int, p float64) error {
	if i < 0 || i >= t.n {
		return fmt.Errorf("sumtree: index %d out of range [0, %d)", i, t.n)
	}
	if p < 0 || math.IsNaN(p) || math.IsInf(p, 0) {
		return fmt.Errorf("sumtree: priority %v must be finite and not negative; priorities are the sampling weights", p)
	}
	j := t.size + i
	delta := p - t.sum[j]
	for ; j >= 1; j /= 2 {
		t.sum[j] += delta
	}
	// Recompute the path from the leaf to avoid drift of the floating sums.
	for j = (t.size + i) / 2; j >= 1; j /= 2 {
		t.sum[j] = t.sum[2*j] + t.sum[2*j+1]
	}
	return nil
}

// Find returns the index of the priority under the point u in [0, Total()),
// so that the probability of index i is Get(i)/Total(). Indices with zero
// priority are never returned, unless the total is zero.
func (t *Tree) Find(u float64) int {
	j := 1
	for j < t.size {
		left := t.sum[2*j]
		if u < left || t.sum[2*j+1] == 0 {
			j = 2 * j
		} else {
			u -= left
			j = 2*j + 1
		}
	}
	i := j - t.size
	if i >= t.n { // rounding at the right edge
		i = t.n - 1
	}
	return i
}
