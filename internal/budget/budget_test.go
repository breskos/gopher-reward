package budget

import (
	"runtime"
	"testing"
)

var sink [][]byte

func TestMallocsCountsTheAllocations(t *testing.T) {
	prev := runtime.GOMAXPROCS(3)
	defer runtime.GOMAXPROCS(prev)
	n := Mallocs(func() {
		for range 10 {
			sink = append(sink, make([]byte, 64))
		}
	})
	sink = nil
	if n < 10 {
		t.Fatalf("counted %d allocations for ten, want at least 10", n)
	}
	if got := runtime.GOMAXPROCS(0); got != 3 {
		t.Fatalf("processor setting %d after the count, want 3", got)
	}
}

func TestMallocsOfNothingIsSmall(t *testing.T) {
	if n := Mallocs(func() {}); n > 5 {
		t.Fatalf("an empty run counted %d allocations", n)
	}
}
