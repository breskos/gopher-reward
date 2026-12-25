package stats

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func approx(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestIQMOfFourValuesIsTheMiddleTwo(t *testing.T) {
	// a quarter of four values is one value cut at each end, leaving the middle two
	if got := IQM([]float64{10, 1, 3, 2}); got != 2.5 {
		t.Fatalf("IQM = %v, want 2.5", got)
	}
}

func TestIQMOfEightValuesCutsTwoAtEachEnd(t *testing.T) {
	v := []float64{100, -100, 1, 2, 3, 4, 5, 6}
	// sorted: -100 1 2 3 4 5 6 100; cut 2 each end: 2 3 4 5 -> mean 3.5
	if got := IQM(v); got != 3.5 {
		t.Fatalf("IQM = %v, want 3.5", got)
	}
}

func TestIQMOfFewValuesKeepsAll(t *testing.T) {
	if got := IQM([]float64{1, 5}); got != 3 {
		t.Fatalf("IQM of two values = %v, want their mean 3", got)
	}
	if got := IQM([]float64{7}); got != 7 {
		t.Fatalf("IQM of one value = %v, want 7", got)
	}
}

func TestIQMDoesNotChangeItsInput(t *testing.T) {
	v := []float64{3, 1, 2, 4}
	IQM(v)
	if v[0] != 3 || v[1] != 1 {
		t.Fatalf("IQM sorted its input: %v", v)
	}
}

func TestIQMOfNoValuesPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("IQM of no values did not panic")
		}
	}()
	IQM(nil)
}

func TestValidateRejectsBadMatrices(t *testing.T) {
	cases := []struct {
		name string
		s    Scores
		want string
	}{
		{"no tasks", Scores{}, "no tasks"},
		{"no runs", Scores{{}}, "no runs"},
		{"ragged", Scores{{1, 2}, {3}}, "task 1 has 1 runs"},
		{"nan", Scores{{1, math.NaN()}}, "must be finite"},
		{"inf", Scores{{math.Inf(1)}}, "must be finite"},
	}
	for _, c := range cases {
		err := c.s.Validate()
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one containing %q", c.name, err, c.want)
		}
	}
	if err := (Scores{{1, 2}, {3, 4}}).Validate(); err != nil {
		t.Errorf("valid matrix rejected: %v", err)
	}
}

func TestAggregateIQMPoolsAllRuns(t *testing.T) {
	s := Scores{{1, 2, 3, 4}, {5, 6, 7, 8}}
	got, err := AggregateIQM(s)
	if err != nil {
		t.Fatal(err)
	}
	// pooled: 1..8, cut two at each end: 3 4 5 6 -> 4.5
	if got != 4.5 {
		t.Fatalf("AggregateIQM = %v, want 4.5", got)
	}
	if _, err := AggregateIQM(Scores{}); err == nil {
		t.Fatal("AggregateIQM accepted no tasks")
	}
}

func TestBootstrapRejectsBadOptions(t *testing.T) {
	s := Scores{{1, 2}}
	if _, err := BootstrapIQM(s, Options{Level: 1.5}); err == nil || !strings.Contains(err.Error(), "level") {
		t.Errorf("level 1.5 accepted: %v", err)
	}
	if _, err := BootstrapIQM(s, Options{Level: -0.1}); err == nil {
		t.Error("negative level accepted")
	}
	if _, err := BootstrapIQM(s, Options{Resamples: 1}); err == nil || !strings.Contains(err.Error(), "resamples") {
		t.Errorf("one resample accepted: %v", err)
	}
	if _, err := BootstrapIQM(Scores{}, Options{}); err == nil {
		t.Error("bootstrap of no tasks accepted")
	}
}

func TestBootstrapIsReproducibleAndContainsThePoint(t *testing.T) {
	s := Scores{{1, 2, 3, 4, 5}, {2, 3, 4, 5, 6}}
	a, err := BootstrapIQM(s, Options{Seed: 9})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := BootstrapIQM(s, Options{Seed: 9})
	if a != b {
		t.Fatalf("same seed, different intervals: %+v and %+v", a, b)
	}
	if !a.Contains(a.Point) || a.Low > a.High {
		t.Fatalf("interval %+v does not contain its point or is inverted", a)
	}
	if a.Low == a.High {
		t.Fatalf("interval has no width for spread runs: %+v", a)
	}
}

func TestStratifiedResamplingKeepsEachTaskOwnRuns(t *testing.T) {
	// task 0 is always 0, task 1 always 5 or 6: resamples must draw task 1's
	// values, never mix them into task 0
	s := Scores{{0, 0, 0}, {5, 6, 5}}
	stat := func(m Scores) float64 { return m[0][0] }
	iv, err := Bootstrap(s, stat, Options{Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if iv.Low != 0 || iv.High != 0 {
		t.Fatalf("task 0 interval %+v, want exactly 0", iv)
	}
	stat = func(m Scores) float64 { return m[1][0] }
	iv, err = Bootstrap(s, stat, Options{Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if iv.Low < 5 || iv.High > 6 {
		t.Fatalf("task 1 interval %+v, want inside [5, 6]", iv)
	}
}

func TestProfileCountsTheRunsAboveEachThreshold(t *testing.T) {
	s := Scores{{0, 1, 2, 3}, {4, 5, 6, 7}}
	got, err := Profile(s, []float64{-1, 3, 7})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{1, 4.0 / 8, 0}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("profile %v, want %v", got, want)
		}
	}
	if _, err := Profile(Scores{}, []float64{0}); err == nil {
		t.Fatal("profile of no tasks accepted")
	}
}

func TestProfileBandBracketsThePoint(t *testing.T) {
	s := Scores{{0, 1, 2, 3, 4}, {1, 2, 3, 4, 5}}
	point, low, high, err := ProfileBand(s, []float64{1, 3}, Options{Seed: 3, Resamples: 500})
	if err != nil {
		t.Fatal(err)
	}
	for i := range point {
		if !(low[i] <= point[i] && point[i] <= high[i]) {
			t.Fatalf("threshold %d: point %v outside band [%v, %v]", i, point[i], low[i], high[i])
		}
	}
	again, _, _, _ := ProfileBand(s, []float64{1, 3}, Options{Seed: 3, Resamples: 500})
	for i := range point {
		if again[i] != point[i] {
			t.Fatal("profile point changed between calls")
		}
	}
}

func TestProfileBandRejectsBadOptions(t *testing.T) {
	s := Scores{{1, 2}}
	if _, _, _, err := ProfileBand(s, []float64{0}, Options{Level: 2}); err == nil {
		t.Error("level 2 accepted")
	}
	if _, _, _, err := ProfileBand(s, []float64{0}, Options{Resamples: 1}); err == nil {
		t.Error("one resample accepted")
	}
	if _, _, _, err := ProfileBand(Scores{}, []float64{0}, Options{}); err == nil {
		t.Error("band of no tasks accepted")
	}
}

func TestProbabilityOfImprovement(t *testing.T) {
	x := Scores{{5, 6}, {7, 8}}
	y := Scores{{1, 2}, {3, 4}}
	p, err := ProbabilityOfImprovement(x, y)
	if err != nil || p != 1 {
		t.Fatalf("x always above y: %v, %v; want 1", p, err)
	}
	p, _ = ProbabilityOfImprovement(y, x)
	if p != 0 {
		t.Fatalf("y always below x: %v; want 0", p)
	}
	same := Scores{{1, 2}, {3, 4}}
	p, _ = ProbabilityOfImprovement(same, same)
	if p != 0.5 {
		t.Fatalf("identical algorithms: %v; want 0.5 (ties count half)", p)
	}
}

func TestProbabilityOfImprovementAveragesTasks(t *testing.T) {
	x := Scores{{2}, {0}}
	y := Scores{{1}, {1}}
	p, err := ProbabilityOfImprovement(x, y)
	if err != nil {
		t.Fatal(err)
	}
	// task 0: x wins (1), task 1: x loses (0) -> average 0.5
	if p != 0.5 {
		t.Fatalf("probability %v, want 0.5", p)
	}
}

func TestProbabilityOfImprovementChecksTheShapes(t *testing.T) {
	if _, err := ProbabilityOfImprovement(Scores{{1}}, Scores{{1}, {2}}); err == nil || !strings.Contains(err.Error(), "same tasks") {
		t.Errorf("different task counts accepted: %v", err)
	}
	if _, err := ProbabilityOfImprovement(Scores{}, Scores{{1}}); err == nil {
		t.Error("empty x accepted")
	}
	if _, err := ProbabilityOfImprovement(Scores{{1}}, Scores{}); err == nil {
		t.Error("empty y accepted")
	}
}

func TestNormalizeAndOptimalityGap(t *testing.T) {
	v, err := Normalize(-100, -200, 0)
	if err != nil || !approx(v, 0.5, 1e-12) {
		t.Fatalf("normalize = %v, %v; want 0.5", v, err)
	}
	if _, err := Normalize(1, 2, 2); err == nil {
		t.Fatal("equal baseline and optimum accepted")
	}
	gap, err := OptimalityGap(Scores{{1, 0.5}, {1.2, 0}})
	if err != nil {
		t.Fatal(err)
	}
	// shortfalls: 0, 0.5, 0 (above 1 counts 0), 1 -> mean 0.375
	if !approx(gap, 0.375, 1e-12) {
		t.Fatalf("gap %v, want 0.375", gap)
	}
	if _, err := OptimalityGap(Scores{}); err == nil {
		t.Fatal("gap of no tasks accepted")
	}
}

// TestBootstrapIntervalCoverage is the gate of v0.21: a 95 % interval must
// contain the true interquartile mean in 90 to 99 % of 200 synthetic
// experiments. Every task draws its runs from a normal distribution with mean
// 0.7; the middle half of a symmetric distribution has the same mean, so the
// true interquartile mean is 0.7.
func TestBootstrapIntervalCoverage(t *testing.T) {
	const (
		experiments = 200
		tasks       = 4
		runs        = 5
		truth       = 0.7
	)
	rng := rand.New(rand.NewPCG(2026, 21))
	covered := 0
	for e := 0; e < experiments; e++ {
		s := make(Scores, tasks)
		for t := range s {
			s[t] = make([]float64, runs)
			for r := range s[t] {
				s[t][r] = truth + rng.NormFloat64()
			}
		}
		iv, err := BootstrapIQM(s, Options{Resamples: 1000, Seed: uint64(e + 1)})
		if err != nil {
			t.Fatal(err)
		}
		if iv.Contains(truth) {
			covered++
		}
	}
	share := float64(covered) / experiments
	if share < 0.90 || share > 0.99 {
		t.Fatalf("interval covered the truth in %.1f %% of experiments, want 90 to 99 %%", 100*share)
	}
	t.Logf("coverage %.1f %% of %d experiments", 100*share, experiments)
}

func TestQuantileInterpolates(t *testing.T) {
	v := []float64{0, 10}
	if got := quantile(v, 0.25); got != 2.5 {
		t.Fatalf("quantile = %v, want 2.5", got)
	}
	if got := quantile([]float64{4}, 0.9); got != 4 {
		t.Fatalf("quantile of one value = %v, want 4", got)
	}
}
