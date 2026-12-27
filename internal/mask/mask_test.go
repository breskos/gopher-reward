package mask

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestCheckRefusesWrongLengthAndNoAction(t *testing.T) {
	if err := Check([]bool{true}, 2); err == nil {
		t.Error("wrong length accepted")
	}
	if err := Check([]bool{false, false}, 2); err == nil {
		t.Error("no allowed action accepted")
	}
	if err := Check([]bool{false, true}, 2); err != nil {
		t.Errorf("valid mask refused: %v", err)
	}
}

func TestRenormalizeRestrictsAndFallsBackToUniform(t *testing.T) {
	got := Renormalize([]float64{0.2, 0.3, 0.5}, []bool{true, false, true})
	want := []float64{0.2 / 0.7, 0, 0.5 / 0.7}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("renormalized %v, want %v", got, want)
		}
	}
	fb := Renormalize([]float64{0, 0, 1}, []bool{true, true, false})
	if fb[0] != 0.5 || fb[1] != 0.5 || fb[2] != 0 {
		t.Fatalf("no mass on the allowed actions gave %v, want a uniform split", fb)
	}
}

func TestApplyGreedyAndRandomKeepTheAllowedActions(t *testing.T) {
	m := []bool{false, true, false, true}
	q := []float64{5, 1, 9, 2}
	Apply(q, m)
	if q[0] != math.Inf(-1) || q[2] != math.Inf(-1) {
		t.Fatalf("forbidden actions not masked: %v", q)
	}
	if Greedy([]float64{5, 1, 9, 2}, m) != 3 {
		t.Fatal("greedy picks a forbidden action")
	}
	if Greedy([]float64{5, 1}, nil) != 0 {
		t.Fatal("nil mask should allow every action")
	}
	rng := rand.New(rand.NewPCG(3, 4))
	seen := map[int]int{}
	for range 2000 {
		seen[Random(rng, m, 4)]++
	}
	if seen[0] != 0 || seen[2] != 0 || seen[1] < 800 || seen[3] < 800 {
		t.Fatalf("random draws %v", seen)
	}
}

func TestGreedyOfNothingIsTheFirstAction(t *testing.T) {
	if got := Greedy(nil, nil); got != 0 {
		t.Fatalf("greedy of no values is %d, want 0", got)
	}
}

func TestCheckBlocksNeedsAnAllowedChoiceInEveryDimension(t *testing.T) {
	sizes := []int{2, 3}
	if err := CheckBlocks([]bool{false, true, true, false, false}, sizes); err != nil {
		t.Fatalf("a valid mask: %v", err)
	}
	if err := CheckBlocks([]bool{true, true, true}, sizes); err == nil {
		t.Error("a mask of the wrong length was accepted")
	}
	if err := CheckBlocks([]bool{true, false, false, false, false}, sizes); err == nil || !strings.Contains(err.Error(), "dimension 1") {
		t.Errorf("a dimension without a choice: %v", err)
	}
}
