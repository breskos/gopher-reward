package sumtree

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestSetRejectsBadInput(t *testing.T) {
	tr, _ := New(4)
	for _, p := range []float64{-1, math.NaN(), math.Inf(1)} {
		if tr.Set(0, p) == nil {
			t.Fatalf("priority %v accepted", p)
		}
	}
	if tr.Set(4, 1) == nil || tr.Set(-1, 1) == nil {
		t.Fatal("index out of range accepted")
	}
	if _, err := New(0); err == nil {
		t.Fatal("empty tree accepted")
	}
}

func TestTotalAndGetFollowSets(t *testing.T) {
	tr, _ := New(5)
	for i, p := range []float64{1, 2, 3, 4, 5} {
		if err := tr.Set(i, p); err != nil {
			t.Fatal(err)
		}
	}
	if tr.Total() != 15 || tr.Get(2) != 3 {
		t.Fatalf("total %v get %v", tr.Total(), tr.Get(2))
	}
	if err := tr.Set(2, 0); err != nil {
		t.Fatal(err)
	}
	if tr.Total() != 12 {
		t.Fatalf("total after change %v, want 12", tr.Total())
	}
}

func TestFindDrawsProportionally(t *testing.T) {
	tr, _ := New(3)
	for i, p := range []float64{1, 0, 3} {
		_ = tr.Set(i, p)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	counts := make([]int, 3)
	const n = 200_000
	for range n {
		counts[tr.Find(rng.Float64()*tr.Total())]++
	}
	if counts[1] != 0 {
		t.Fatalf("zero priority drawn %d times", counts[1])
	}
	if got := float64(counts[2]) / n; math.Abs(got-0.75) > 0.01 {
		t.Fatalf("frequency of the priority 3 is %v, want 0.75", got)
	}
}
