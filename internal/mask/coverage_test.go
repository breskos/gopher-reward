package mask

import (
	"math/rand/v2"
	"testing"
)

func TestApplyWithoutAMaskChangesNothing(t *testing.T) {
	q := []float64{1, 2}
	Apply(q, nil)
	if q[0] != 1 || q[1] != 2 {
		t.Fatalf("q changed to %v", q)
	}
}

func TestRandomPicksOnlyAllowedActions(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 5))
	m := []bool{false, true, false, true}
	seen := map[int]bool{}
	for range 200 {
		seen[Random(rng, m, 4)] = true
	}
	if seen[0] || seen[2] || !seen[1] || !seen[3] {
		t.Fatalf("picked %v, want only 1 and 3", seen)
	}
	// The last allowed action is returned when the draw falls on it.
	for range 50 {
		if a := Random(rng, []bool{true, false, false, true}, 4); a != 0 && a != 3 {
			t.Fatalf("picked forbidden action %d", a)
		}
	}
}
