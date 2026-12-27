package metrics

import "math"

// Training holds the gauges of a training loop: the updates and environment
// steps done and the mean return of the last report. Every learner reports
// its progress through a Progress callback in its configuration; Report takes
// the numbers from it.
//
//	tm, err := metrics.NewTraining(reg, "shop_ppo")
//	cfg.Progress = func(it pg.Iteration) { tm.Report(it.Index, it.Steps, it.MeanReturn) }
type Training struct {
	updates, steps, mean *Gauge
}

// NewTraining registers the gauges <prefix>_updates, <prefix>_steps and
// <prefix>_mean_return.
func NewTraining(r *Registry, prefix string) (*Training, error) {
	t := &Training{}
	for _, g := range []struct {
		dst        **Gauge
		name, help string
	}{
		{&t.updates, "updates", "Updates (or iterations) of the training loop so far."},
		{&t.steps, "steps", "Environment steps (or gradient steps of an offline learner) so far."},
		{&t.mean, "mean_return", "Mean return of the episodes of the last report."},
	} {
		v, err := r.NewGauge(prefix+"_"+g.name, g.help)
		if err != nil {
			return nil, err
		}
		*g.dst = v
	}
	return t, nil
}

// Report sets the gauges. A mean return that is NaN, as for a report without a
// finished episode, leaves the last one.
func (t *Training) Report(updates, steps int, meanReturn float64) {
	t.updates.Set(float64(updates))
	t.steps.Set(float64(steps))
	if !math.IsNaN(meanReturn) {
		t.mean.Set(meanReturn)
	}
}
