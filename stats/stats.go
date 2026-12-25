// Package stats judges an algorithm on several tasks and several seeds. A score
// matrix has one row per task and one column per run (seed). With few runs a
// mean or the best seed can pass a gate by chance, so the functions here report
// what the spread of the runs supports: the interquartile mean over all runs, a
// stratified bootstrap interval that resamples the runs of every task, the share
// of runs above a threshold (a performance profile), the probability that one
// algorithm beats another, and the gap to an optimum.
//
// The methods follow Agarwal et al., "Deep Reinforcement Learning at the Edge of
// the Statistical Precipice" (NeurIPS 2021). The package has no dependencies.
package stats

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
)

// Scores is a matrix with one row per task and one column per run. Every row
// has the same number of runs, and every score is a finite number.
type Scores [][]float64

// Interval is an estimate with its percentile bootstrap interval.
type Interval struct {
	// Point is the estimate on the scores as they are.
	Point float64
	// Low and High bound the interval at the level asked for.
	Low, High float64
}

// Contains reports whether v lies within the interval.
func (iv Interval) Contains(v float64) bool {
	return v >= iv.Low && v <= iv.High
}

// Options controls the bootstrap.
type Options struct {
	// Resamples is the number of bootstrap resamples. Zero selects 2000.
	Resamples int
	// Level is the confidence level of the interval. Zero selects 0.95.
	Level float64
	// Seed makes the resampling reproducible.
	Seed uint64
}

const (
	defaultResamples = 2000
	defaultLevel     = 0.95
	// iqmTrim is the share cut from each end of the sorted values for the
	// interquartile mean: a quarter, so the middle half remains.
	iqmTrim = 0.25
)

func (o Options) resamples() int {
	if o.Resamples == 0 {
		return defaultResamples
	}
	return o.Resamples
}

func (o Options) level() float64 {
	if o.Level == 0 {
		return defaultLevel
	}
	return o.Level
}

// Validate reports whether the matrix can be used: at least one task, at least
// one run, the same number of runs in every task, and finite scores.
func (s Scores) Validate() error {
	if len(s) == 0 {
		return errors.New("stats: no tasks; pass one row of scores per task")
	}
	runs := len(s[0])
	if runs == 0 {
		return errors.New("stats: the first task has no runs; every task needs at least one score")
	}
	for t, row := range s {
		if len(row) != runs {
			return fmt.Errorf("stats: task %d has %d runs, task 0 has %d; every task needs the same number of runs", t, len(row), runs)
		}
		for r, v := range row {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("stats: score of task %d run %d is %v; scores must be finite", t, r, v)
			}
		}
	}
	return nil
}

// Pooled returns all scores of the matrix in one slice.
func (s Scores) Pooled() []float64 {
	out := make([]float64, 0, len(s)*len(s[0]))
	for _, row := range s {
		out = append(out, row...)
	}
	return out
}

// IQM returns the interquartile mean of the values: the mean of the middle half
// of them after sorting. It resists outliers and changes little when a few runs
// are added or removed. Values are not changed. It panics on an empty slice;
// use [Scores.Validate] first.
func IQM(values []float64) float64 {
	if len(values) == 0 {
		panic("stats: IQM of no values")
	}
	sorted := append([]float64(nil), values...)
	sort.Float64s(sorted)
	cut := int(iqmTrim * float64(len(sorted)))
	middle := sorted[cut : len(sorted)-cut]
	return mean(middle)
}

func mean(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x
	}
	return sum / float64(len(v))
}

// AggregateIQM is the interquartile mean of all runs of all tasks pooled.
func AggregateIQM(s Scores) (float64, error) {
	if err := s.Validate(); err != nil {
		return 0, err
	}
	return IQM(s.Pooled()), nil
}

// BootstrapIQM is the interquartile mean of all runs pooled, with a stratified
// bootstrap interval: every task's runs are resampled with replacement on their
// own, so the interval reflects the runs of each task.
func BootstrapIQM(s Scores, opt Options) (Interval, error) {
	return Bootstrap(s, func(m Scores) float64 { return IQM(m.Pooled()) }, opt)
}

// Bootstrap applies stat to the score matrix and to resamples of it, and
// returns the percentile interval of the resampled values. Every resample draws
// the runs of each task with replacement, so the number of tasks and runs stays
// the same (a stratified bootstrap).
func Bootstrap(s Scores, stat func(Scores) float64, opt Options) (Interval, error) {
	if err := s.Validate(); err != nil {
		return Interval{}, err
	}
	level := opt.level()
	if !(level > 0 && level < 1) {
		return Interval{}, fmt.Errorf("stats: level %v outside (0, 1); use 0.95 for a 95 %% interval", level)
	}
	n := opt.resamples()
	if n < 2 {
		return Interval{}, fmt.Errorf("stats: %d resamples; a bootstrap interval needs at least 2", n)
	}
	rng := rand.New(rand.NewPCG(opt.Seed, 0x5747))
	runs := len(s[0])
	values := make([]float64, n)
	resample := make(Scores, len(s))
	for t := range resample {
		resample[t] = make([]float64, runs)
	}
	for i := range values {
		for t, row := range s {
			for r := range resample[t] {
				resample[t][r] = row[rng.IntN(runs)]
			}
		}
		values[i] = stat(resample)
	}
	sort.Float64s(values)
	alpha := (1 - level) / 2
	return Interval{
		Point: stat(s),
		Low:   quantile(values, alpha),
		High:  quantile(values, 1-alpha),
	}, nil
}

// quantile returns the q-quantile of sorted values by linear interpolation.
func quantile(sorted []float64, q float64) float64 {
	pos := q * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

// Profile is the performance profile of a score matrix: for every threshold, the
// share of all runs whose score is above it (Agarwal et al. use the normalized
// scores, so the thresholds are on that scale).
func Profile(s Scores, thresholds []float64) ([]float64, error) {
	if err := s.Validate(); err != nil {
		return nil, err
	}
	pooled := s.Pooled()
	out := make([]float64, len(thresholds))
	for i, tau := range thresholds {
		above := 0
		for _, v := range pooled {
			if v > tau {
				above++
			}
		}
		out[i] = float64(above) / float64(len(pooled))
	}
	return out, nil
}

// ProfileBand returns the performance profile with its band: the lower and upper
// percentile bounds over stratified bootstrap resamples, at every threshold.
func ProfileBand(s Scores, thresholds []float64, opt Options) (point, low, high []float64, err error) {
	point, err = Profile(s, thresholds)
	if err != nil {
		return nil, nil, nil, err
	}
	level := opt.level()
	if !(level > 0 && level < 1) {
		return nil, nil, nil, fmt.Errorf("stats: level %v outside (0, 1); use 0.95 for a 95 %% band", level)
	}
	n := opt.resamples()
	if n < 2 {
		return nil, nil, nil, fmt.Errorf("stats: %d resamples; a band needs at least 2", n)
	}
	rng := rand.New(rand.NewPCG(opt.Seed, 0x5042))
	runs := len(s[0])
	curves := make([][]float64, len(thresholds))
	for i := range curves {
		curves[i] = make([]float64, n)
	}
	resample := make(Scores, len(s))
	for t := range resample {
		resample[t] = make([]float64, runs)
	}
	for k := 0; k < n; k++ {
		for t, row := range s {
			for r := range resample[t] {
				resample[t][r] = row[rng.IntN(runs)]
			}
		}
		prof, _ := Profile(resample, thresholds)
		for i, v := range prof {
			curves[i][k] = v
		}
	}
	low = make([]float64, len(thresholds))
	high = make([]float64, len(thresholds))
	alpha := (1 - level) / 2
	for i := range curves {
		sort.Float64s(curves[i])
		low[i] = quantile(curves[i], alpha)
		high[i] = quantile(curves[i], 1-alpha)
	}
	return point, low, high, nil
}

// ProbabilityOfImprovement is the probability that algorithm x beats algorithm y
// on a random task and a random pair of runs, averaged over the tasks. For each
// task it compares every run of x with every run of y; a tie counts half. The
// two matrices must have the same number of tasks.
func ProbabilityOfImprovement(x, y Scores) (float64, error) {
	if err := x.Validate(); err != nil {
		return 0, fmt.Errorf("x: %w", err)
	}
	if err := y.Validate(); err != nil {
		return 0, fmt.Errorf("y: %w", err)
	}
	if len(x) != len(y) {
		return 0, fmt.Errorf("stats: x has %d tasks, y has %d; compare the same tasks", len(x), len(y))
	}
	total := 0.0
	for t := range x {
		wins := 0.0
		for _, a := range x[t] {
			for _, b := range y[t] {
				switch {
				case a > b:
					wins++
				case a == b:
					wins += 0.5
				}
			}
		}
		total += wins / float64(len(x[t])*len(y[t]))
	}
	return total / float64(len(x)), nil
}

// Normalize maps a score to the scale of the gap: 0 at the baseline (for
// example a random policy) and 1 at the optimum. Use it before the profile and
// the gap when the tasks have different scales.
func Normalize(score, baseline, optimum float64) (float64, error) {
	if optimum == baseline {
		return 0, fmt.Errorf("stats: optimum and baseline are both %v; the scale is undefined", optimum)
	}
	return (score - baseline) / (optimum - baseline), nil
}

// OptimalityGap is the mean shortfall of the normalized scores below the optimum:
// the average over all runs of max(0, 1 − score). A gap of 0 means every run
// reached the optimum; a gap of 1 means no run did better than the baseline.
// The scores must already be normalized with [Normalize].
func OptimalityGap(normalized Scores) (float64, error) {
	if err := normalized.Validate(); err != nil {
		return 0, err
	}
	sum := 0.0
	pooled := normalized.Pooled()
	for _, v := range pooled {
		sum += math.Max(0, 1-v)
	}
	return sum / float64(len(pooled)), nil
}
