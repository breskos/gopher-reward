// Package gate runs and judges the learning gates of the repository. A gate
// trains a learner on several seeds and compares a score per seed with a
// threshold that was written down before the first run.
//
// The method (see docs/gates.md):
//   - Development seeds (1 to 99) may be looked at and used to choose settings.
//     Confirmation seeds (101 to 110) are used once, for the gate itself.
//   - A gate passes when the interquartile mean of the scores over the seeds
//     meets the threshold and at least MinShare of the seeds meet it on their
//     own. The interquartile mean is robust to one bad or one lucky seed; the
//     share keeps a gate from passing on a few good seeds.
//   - The report gives the interquartile mean with a 95 % stratified bootstrap
//     interval, the share, and every score, met or not.
package gate

import (
	"errors"
	"fmt"
	"runtime"
	"sort"
	"strings"
	"sync"

	"github.com/breskos/gopher-reward/stats"
)

// ConfirmSeeds are the seeds of a gate's confirmation run. They are not used to
// choose settings.
var ConfirmSeeds = []uint64{101, 102, 103, 104, 105, 106, 107, 108, 109, 110}

// NextSeeds are the seeds of a gate's next version, once a version has spent
// ConfirmSeeds: a new version never runs again on seeds whose results are known.
var NextSeeds = []uint64{111, 112, 113, 114, 115, 116, 117, 118, 119, 120}

// ThirdSeeds are the seeds of a gate's version after the one on NextSeeds, once
// a gate has spent both ConfirmSeeds and NextSeeds.
var ThirdSeeds = []uint64{121, 122, 123, 124, 125, 126, 127, 128, 129, 130}

// DefaultMinShare is the share of seeds that must meet the threshold on their own.
const DefaultMinShare = 0.7

// Run calls f for every seed, at most GOMAXPROCS at a time, and returns the
// results in the order of the seeds. The first error is returned after all calls
// have finished.
func Run[T any](seeds []uint64, f func(seed uint64) (T, error)) ([]T, error) {
	out := make([]T, len(seeds))
	errs := make([]error, len(seeds))
	sem := make(chan struct{}, runtime.GOMAXPROCS(0))
	var wg sync.WaitGroup
	for i, seed := range seeds {
		wg.Add(1)
		go func() {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			out[i], errs[i] = f(seed)
		}()
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			return out, fmt.Errorf("seed %d: %w", seeds[i], err)
		}
	}
	return out, nil
}

// Criterion is a threshold on a score.
type Criterion struct {
	// Name says what the score is, for the report.
	Name string
	// Threshold is the value a score must meet.
	Threshold float64
	// AtMost turns the comparison round: a score meets the threshold when it is
	// at most Threshold (a cost), instead of at least (a return).
	AtMost bool
	// MinShare is the share of seeds that must meet the threshold on their own.
	// Zero selects DefaultMinShare.
	MinShare float64
}

// meets reports whether v meets the threshold.
func (c Criterion) meets(v float64) bool {
	if c.AtMost {
		return v <= c.Threshold
	}
	return v >= c.Threshold
}

// Report is the judgement of one criterion over the seeds.
type Report struct {
	Criterion Criterion
	Seeds     []uint64
	Scores    []float64
	// IQM is the interquartile mean of the scores, with its 95 % bootstrap interval.
	IQM stats.Interval
	// Share is the share of seeds whose score meets the threshold.
	Share float64
	// Pass reports whether the IQM meets the threshold and Share is at least MinShare.
	Pass bool
}

// Judge compares the scores of the seeds with the criterion.
func Judge(seeds []uint64, scores []float64, c Criterion) (Report, error) {
	if len(seeds) != len(scores) {
		return Report{}, fmt.Errorf("gate: %d seeds and %d scores", len(seeds), len(scores))
	}
	if len(scores) == 0 {
		return Report{}, errors.New("gate: no scores")
	}
	if c.MinShare == 0 {
		c.MinShare = DefaultMinShare
	}
	if !(c.MinShare > 0 && c.MinShare <= 1) {
		return Report{}, fmt.Errorf("gate: MinShare %v outside (0, 1]", c.MinShare)
	}
	iv, err := stats.BootstrapIQM(stats.Scores{scores}, stats.Options{Seed: 1})
	if err != nil {
		return Report{}, fmt.Errorf("gate: %w", err)
	}
	met := 0
	for _, v := range scores {
		if c.meets(v) {
			met++
		}
	}
	share := float64(met) / float64(len(scores))
	return Report{
		Criterion: c, Seeds: append([]uint64(nil), seeds...), Scores: append([]float64(nil), scores...),
		IQM: iv, Share: share, Pass: c.meets(iv.Point) && share >= c.MinShare,
	}, nil
}

// String formats the report on one line, followed by the scores in seed order.
func (r Report) String() string {
	cmp := "≥"
	if r.Criterion.AtMost {
		cmp = "≤"
	}
	verdict := "met"
	if !r.Pass {
		verdict = "NOT met"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%s: IQM %.3g [%.3g, %.3g] (threshold %s %.3g), %.0f %% of seeds meet it (need %.0f %%): %s; scores:",
		r.Criterion.Name, r.IQM.Point, r.IQM.Low, r.IQM.High, cmp, r.Criterion.Threshold,
		100*r.Share, 100*r.Criterion.MinShare, verdict)
	for i, v := range r.Scores {
		fmt.Fprintf(&b, " %d=%.3g", r.Seeds[i], v)
	}
	return b.String()
}

// Median returns the median of the values; it does not change them.
func Median(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	s := append([]float64(nil), values...)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// TB is the part of testing.TB a gate uses, so that the package does not import
// testing.
type TB interface {
	Helper()
	Logf(format string, args ...any)
	Errorf(format string, args ...any)
}

// Assert logs the report and fails t when the criterion is not met.
func Assert(t TB, r Report) {
	t.Helper()
	t.Logf("%s", r)
	if !r.Pass {
		t.Errorf("gate %q not met: IQM %.3g, share %.0f %%", r.Criterion.Name, r.IQM.Point, 100*r.Share)
	}
}

// Improvement returns the probability that a run with a score from x beats a
// run with a score from y (higher is better, a tie counts half), with its 95 %
// bootstrap interval: each resample draws the runs of x and of y with
// replacement, separately. A comparison "x is better than y" passes when the
// lower end of the interval is above 0.5. x and y must have the same length.
func Improvement(x, y []float64) (stats.Interval, error) {
	if len(x) != len(y) {
		return stats.Interval{}, fmt.Errorf("gate: %d and %d scores; compare the same seeds", len(x), len(y))
	}
	poi := func(m stats.Scores) float64 {
		p, _ := stats.ProbabilityOfImprovement(stats.Scores{m[0]}, stats.Scores{m[1]})
		return p
	}
	iv, err := stats.Bootstrap(stats.Scores{x, y}, poi, stats.Options{Seed: 1})
	if err != nil {
		return stats.Interval{}, fmt.Errorf("gate: %w", err)
	}
	return iv, nil
}
