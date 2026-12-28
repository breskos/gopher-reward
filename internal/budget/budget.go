// Package budget counts the heap allocations of a run for the allocation budget
// tests of the algorithms.
//
// The count is taken with one processor, so it cannot depend on the machine. Up to
// gopher-learn v0.15 the networks split large layers over goroutines that each
// allocated, and the count grew with the processors; since v0.21 the networks keep
// a persistent pool of workers, and a run allocates as much on twelve processors as
// on one (docs/performance.md). The budgets keep the single processor; MallocsOn
// counts on several, for the test that holds the pool to that.
package budget

import (
	"runtime"
)

// Mallocs returns the number of heap objects f allocates while it runs on one
// processor, and restores the processor setting afterwards.
func Mallocs(f func()) uint64 { return MallocsOn(1, f) }

// MallocsOn returns the number of heap objects f allocates while it runs on
// procs processors, and restores the processor setting afterwards.
func MallocsOn(procs int, f func()) uint64 {
	prev := runtime.GOMAXPROCS(procs)
	defer runtime.GOMAXPROCS(prev)
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	f()
	runtime.ReadMemStats(&after)
	return after.Mallocs - before.Mallocs
}
