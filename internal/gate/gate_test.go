package gate

import (
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRunKeepsTheSeedOrderAndRunsAll(t *testing.T) {
	var calls atomic.Int32
	seeds := []uint64{5, 3, 9, 1}
	got, err := Run(seeds, func(s uint64) (uint64, error) {
		calls.Add(1)
		return s * 10, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range seeds {
		if got[i] != s*10 {
			t.Fatalf("result %d is %d, want %d", i, got[i], s*10)
		}
	}
	if calls.Load() != 4 {
		t.Fatalf("%d calls, want 4", calls.Load())
	}
}

func TestRunReportsTheFirstError(t *testing.T) {
	_, err := Run([]uint64{1, 2, 3}, func(s uint64) (int, error) {
		if s >= 2 {
			return 0, fmt.Errorf("boom %d", s)
		}
		return 1, nil
	})
	if err == nil || !strings.Contains(err.Error(), "seed 2") {
		t.Fatalf("error %v, want the one of seed 2", err)
	}
}

func TestJudgePassesOnTheIQMAndTheShare(t *testing.T) {
	seeds := []uint64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	// One very bad seed: the IQM ignores it and 9 of 10 meet the threshold.
	scores := []float64{500, 480, 470, 500, 450, 490, 20, 500, 460, 499}
	r, err := Judge(seeds, scores, Criterion{Name: "return", Threshold: 400})
	if err != nil {
		t.Fatal(err)
	}
	if !r.Pass || r.Share != 0.9 {
		t.Fatalf("pass %v share %v, want a pass with share 0.9", r.Pass, r.Share)
	}
	if !(r.IQM.Low <= r.IQM.Point && r.IQM.Point <= r.IQM.High) {
		t.Fatalf("interval %+v does not hold its point", r.IQM)
	}
	if !strings.Contains(r.String(), "met;") || !strings.Contains(r.String(), "7=20") {
		t.Fatalf("report %q misses the verdict or a score", r)
	}
}

func TestJudgeFailsOnTooFewSeeds(t *testing.T) {
	seeds := []uint64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	// The IQM meets 400, but only 6 of 10 seeds do.
	scores := []float64{500, 500, 500, 500, 500, 500, 390, 390, 390, 390}
	r, err := Judge(seeds, scores, Criterion{Name: "return", Threshold: 400})
	if err != nil {
		t.Fatal(err)
	}
	if r.Pass || r.Share != 0.6 {
		t.Fatalf("pass %v share %v, want a fail with share 0.6", r.Pass, r.Share)
	}
	if !strings.Contains(r.String(), "NOT met") {
		t.Fatalf("report %q does not say NOT met", r)
	}
}

func TestJudgeAtMostForCosts(t *testing.T) {
	seeds := []uint64{1, 2, 3, 4}
	r, err := Judge(seeds, []float64{3, 4, 5, 4}, Criterion{Name: "cost", Threshold: 4, AtMost: true, MinShare: 0.75})
	if err != nil {
		t.Fatal(err)
	}
	if !r.Pass || !strings.Contains(r.String(), "≤ 4") {
		t.Fatalf("pass %v report %q, want a pass at most 4", r.Pass, r)
	}
}

func TestJudgeRejectsBadInput(t *testing.T) {
	if _, err := Judge([]uint64{1}, []float64{1, 2}, Criterion{}); err == nil {
		t.Error("length mismatch accepted")
	}
	if _, err := Judge(nil, nil, Criterion{}); err == nil {
		t.Error("no scores accepted")
	}
	if _, err := Judge([]uint64{1}, []float64{1}, Criterion{MinShare: 1.5}); err == nil {
		t.Error("share above one accepted")
	}
	if _, err := Judge([]uint64{1}, []float64{1}, Criterion{MinShare: -1}); err == nil {
		t.Error("negative share accepted")
	}
}

func TestJudgeReportsAStatsError(t *testing.T) {
	inf := 1.0
	for range 2000 {
		inf *= 10
	}
	if _, err := Judge([]uint64{1}, []float64{inf}, Criterion{}); err == nil {
		t.Error("an infinite score accepted")
	}
}

func TestMedian(t *testing.T) {
	for _, c := range []struct {
		in   []float64
		want float64
	}{{nil, 0}, {[]float64{3}, 3}, {[]float64{4, 1, 3}, 3}, {[]float64{4, 1, 3, 2}, 2.5}} {
		if got := Median(c.in); got != c.want {
			t.Errorf("median of %v is %v, want %v", c.in, got, c.want)
		}
	}
}

type recorder struct {
	logs, errs []string
}

func (r *recorder) Helper()                   {}
func (r *recorder) Logf(f string, a ...any)   { r.logs = append(r.logs, fmt.Sprintf(f, a...)) }
func (r *recorder) Errorf(f string, a ...any) { r.errs = append(r.errs, fmt.Sprintf(f, a...)) }
func (r *recorder) failed() bool              { return len(r.errs) > 0 }
func (r *recorder) has(s string) bool         { return strings.Contains(strings.Join(r.logs, "\n"), s) }
func (r *recorder) firstError() error         { return errors.New(strings.Join(r.errs, "; ")) }

func TestAssertLogsAndFails(t *testing.T) {
	pass, _ := Judge([]uint64{1, 2}, []float64{5, 5}, Criterion{Name: "a", Threshold: 1})
	fail, _ := Judge([]uint64{1, 2}, []float64{0, 0}, Criterion{Name: "b", Threshold: 1})
	var r recorder
	Assert(&r, pass)
	if r.failed() || !r.has("a: IQM") {
		t.Fatalf("a passing report failed or was not logged: %v", r.firstError())
	}
	Assert(&r, fail)
	if !r.failed() {
		t.Fatal("a failing report did not fail")
	}
}

func TestImprovement(t *testing.T) {
	better := []float64{5, 6, 7, 8, 9}
	worse := []float64{1, 2, 3, 4, 4.5}
	iv, err := Improvement(better, worse)
	if err != nil {
		t.Fatal(err)
	}
	if iv.Point != 1 || iv.Low <= 0.5 {
		t.Errorf("clear improvement: %+v, want point 1 and a low end above 0.5", iv)
	}
	same, err := Improvement(worse, worse)
	if err != nil {
		t.Fatal(err)
	}
	if same.Point != 0.5 || same.Low > 0.5 {
		t.Errorf("no improvement: %+v, want point 0.5 and a low end at most 0.5", same)
	}
	if _, err := Improvement(better, worse[:2]); err == nil {
		t.Error("different lengths accepted")
	}
	if _, err := Improvement(nil, nil); err == nil {
		t.Error("no scores accepted")
	}
}

// The seed sets of the versions of a gate never overlap, and none of them is a
// development seed (1 to 99).
func TestSeedSetsAreDisjointAndFresh(t *testing.T) {
	seen := map[uint64]bool{}
	for _, set := range [][]uint64{ConfirmSeeds, NextSeeds, ThirdSeeds} {
		if len(set) != 10 {
			t.Fatalf("a seed set of %d seeds, want 10", len(set))
		}
		for _, s := range set {
			if s < 100 || seen[s] {
				t.Fatalf("seed %d is a development seed or in two sets", s)
			}
			seen[s] = true
		}
	}
}
