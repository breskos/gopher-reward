package offline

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
