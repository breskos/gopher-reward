// Package budget counts the heap allocations of a run for the allocation budget
// tests of the algorithms.
//
// The count is taken with one processor, so it does not depend on the machine: the
// networks of gopher-learn split large layers over GOMAXPROCS goroutines, and each
// goroutine allocates. Single-processor counts are the reproducible measure of how
// much a run allocates; the goroutines add a fixed amount per batch on top.
package budget

import (
	"runtime"
)

// Mallocs returns the number of heap objects f allocates while it runs on one
// processor, and restores the processor setting afterwards.
func Mallocs(f func()) uint64 {
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	var before, after runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&before)
	f()
	runtime.ReadMemStats(&after)
	return after.Mallocs - before.Mallocs
}
