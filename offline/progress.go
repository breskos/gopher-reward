package offline

import "iter"

// ReportEvery is the number of gradient steps between two calls of a
// configuration's Progress; the last step is always reported.
const ReportEvery = 1000

// Iteration reports the progress of an offline run.
type Iteration struct {
	// Steps is the number of gradient steps done so far.
	Steps int
	// TotalSteps is the number of gradient steps of the run.
	TotalSteps int
}

// steps yields the step indexes 0 to total−1 and calls progress, when it is not
// nil, after every ReportEvery steps and after the last.
func steps(total int, progress func(Iteration)) iter.Seq[int] {
	return func(yield func(int) bool) {
		for s := range total {
			if !yield(s) {
				return
			}
			if done := s + 1; progress != nil && (done%ReportEvery == 0 || done == total) {
				progress(Iteration{Steps: done, TotalSteps: total})
			}
		}
	}
}
