// Package mask holds the action masks the algorithms share: a mask says which
// discrete actions are allowed in a state, and the algorithms restrict their
// policies and values to them.
//
// A mask is a slice with one entry per action, true for an allowed action. A nil
// mask allows every action wherever a mask is optional.
package mask

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// minProb bounds probabilities away from zero before a logarithm is taken, as
// the algorithms do elsewhere.
const minProb = 1e-12

// Check verifies a mask for n actions: it has one entry per action and allows at
// least one of them.
func Check(m []bool, n int) error {
	if len(m) != n {
		return fmt.Errorf("ActionMask returned %d entries for %d actions; return one bool per action", len(m), n)
	}
	for _, ok := range m {
		if ok {
			return nil
		}
	}
	return errors.New("ActionMask allows no action; at least one action must be allowed in every state")
}

// Renormalize restricts the distribution p to the allowed actions and renormalizes
// it. Where the policy puts no mass on the allowed actions, they share the mass
// uniformly, so the distribution stays defined.
func Renormalize(p []float64, m []bool) []float64 {
	q := make([]float64, len(p))
	sum, allowed := 0.0, 0
	for i, ok := range m {
		if ok {
			sum += p[i]
			allowed++
		}
	}
	for i, ok := range m {
		if !ok {
			continue
		}
		if sum < minProb {
			q[i] = 1 / float64(allowed)
		} else {
			q[i] = p[i] / sum
		}
	}
	return q
}

// Apply sets the value of every forbidden action to minus infinity, in place, so
// that an argmax or a maximum over the actions never picks it. A nil mask changes
// nothing.
func Apply(q []float64, m []bool) {
	if m == nil {
		return
	}
	for i, ok := range m {
		if !ok {
			q[i] = math.Inf(-1)
		}
	}
}

// Greedy returns the allowed action with the highest value in q, without changing
// q. A nil mask allows every action. Check has been run on the mask.
func Greedy(q []float64, m []bool) int {
	best, bestV := -1, math.Inf(-1)
	for a, v := range q {
		if (m == nil || m[a]) && (best < 0 || v > bestV) {
			best, bestV = a, v
		}
	}
	if best < 0 {
		return 0
	}
	return best
}

// Random draws an action uniformly among the allowed ones among n actions. A nil
// mask allows all of them.
func Random(rng *rand.Rand, m []bool, n int) int {
	if m == nil {
		return rng.IntN(n)
	}
	allowed := 0
	for _, ok := range m {
		if ok {
			allowed++
		}
	}
	k := rng.IntN(allowed)
	a := 0
	for i, ok := range m {
		if ok {
			a = i
			if k == 0 {
				break
			}
			k--
		}
	}
	return a
}

// CheckBlocks verifies a mask of a multi-discrete action: one entry per choice of
// every dimension, the dimensions one after the other, and an allowed choice in
// each dimension.
func CheckBlocks(m []bool, sizes []int) error {
	total := 0
	for _, n := range sizes {
		total += n
	}
	if len(m) != total {
		return fmt.Errorf("ActionMask returned %d entries for a multi-discrete action with %d choices in all; return one bool per choice of every dimension", len(m), total)
	}
	off := 0
	for k, n := range sizes {
		if err := Check(m[off:off+n], n); err != nil {
			return fmt.Errorf("dimension %d: %w", k, err)
		}
		off += n
	}
	return nil
}
