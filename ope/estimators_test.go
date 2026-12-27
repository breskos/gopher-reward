package ope

import (
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

const (
	logEps = 0.2
	nLog   = 20000
	noise  = 0.1
)

type truth struct {
	best, worst, uniform float64
}

func truths(t *testing.T) truth {
	t.Helper()
	return truth{
		best:    trueValue(bestPolicy),
		worst:   trueValue(worstPolicy),
		uniform: trueValue(uniformPolicy),
	}
}

func TestEstimatorsRecoverTrueValues(t *testing.T) {
	if testing.Short() {
		t.Skip("quality test: trains and simulates, run without -short")
	}
	data := collect(t, nLog, logEps, noise, 1)
	model, err := FitRewardModel(data, numActions, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	tr := truths(t)
	cases := []struct {
		name   string
		target Probabilities
		value  float64
	}{
		{"best", bestPolicy, tr.best},
		{"uniform", uniformPolicy, tr.uniform},
		{"worst", worstPolicy, tr.worst},
	}
	for _, c := range cases {
		ips, err := IPS(data, c.target, Options{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		snips, err := SNIPS(data, c.target, Options{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		dr, err := DR(data, c.target, model, Options{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		for name, e := range map[string]Estimate{"IPS": ips, "SNIPS": snips, "DR": dr} {
			// The 95 % half width is about two standard errors, so an error
			// beyond three standard errors (1.5 half widths) is a real problem.
			half := (e.High - e.Low) / 2
			if math.Abs(e.Value-c.value) > math.Max(1.5*half, 0.01) {
				t.Errorf("%s %s: %.4f, true value %.4f, half width %.4f",
					c.name, name, e.Value, c.value, half)
			}
			if e.N != nLog || e.Low > e.Value || e.High < e.Value {
				t.Errorf("%s %s: malformed estimate %+v", c.name, name, e)
			}
		}
	}
}

// TestIntervalsCoverTheTruth checks the coverage of the 95 % intervals over
// many independent logs: about 95 % of them must contain the true value.
func TestIntervalsCoverTheTruth(t *testing.T) {
	if testing.Short() {
		t.Skip("coverage needs many logs")
	}
	tr := truths(t)
	const reps = 60
	covered := map[string]int{}
	for rep := range reps {
		data := collect(t, 4000, logEps, noise, uint64(100+rep))
		model, err := FitRewardModel(data, numActions, 1e-3)
		if err != nil {
			t.Fatal(err)
		}
		opt := Options{Seed: uint64(rep), Bootstrap: 400}
		for _, c := range []struct {
			name  string
			value float64
			est   func() (Estimate, error)
		}{
			{"IPS-uniform", tr.uniform, func() (Estimate, error) { return IPS(data, uniformPolicy, opt) }},
			{"SNIPS-uniform", tr.uniform, func() (Estimate, error) { return SNIPS(data, uniformPolicy, opt) }},
			{"DR-uniform", tr.uniform, func() (Estimate, error) { return DR(data, uniformPolicy, model, opt) }},
			{"SNIPS-best", tr.best, func() (Estimate, error) { return SNIPS(data, bestPolicy, opt) }},
			{"DR-best", tr.best, func() (Estimate, error) { return DR(data, bestPolicy, model, opt) }},
		} {
			e, err := c.est()
			if err != nil {
				t.Fatal(err)
			}
			if e.Contains(c.value) {
				covered[c.name]++
			}
		}
	}
	for name, n := range covered {
		rate := float64(n) / reps
		t.Logf("%-14s coverage %.2f", name, rate)
		if rate < 0.8 {
			t.Errorf("%s: intervals cover the truth in %.0f%% of %d logs, nominal 95%%", name, 100*rate, reps)
		}
	}
}

func TestPoliciesAreRankedCorrectly(t *testing.T) {
	if testing.Short() {
		t.Skip("quality test: trains and simulates, run without -short")
	}
	data := collect(t, nLog, logEps, noise, 2)
	if _, err := DR(data, bestPolicy, nil, Options{}); err == nil {
		t.Fatal("DR without a reward model accepted")
	}
	model, err := FitRewardModel(data, numActions, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	bestDR, _ := DR(data, bestPolicy, model, Options{Seed: 2})
	uniDR, _ := DR(data, uniformPolicy, model, Options{Seed: 2})
	worstDR, _ := DR(data, worstPolicy, model, Options{Seed: 2})
	if !(bestDR.Low > uniDR.High && uniDR.Low > worstDR.High) {
		t.Fatalf("policies not separated by their intervals: best %+v, uniform %+v, worst %+v",
			bestDR, uniDR, worstDR)
	}
}

// TestDoublyRobustWithWrongPropensities checks the defining property of DR: with
// an exact reward model, the estimate stays right when the logged probabilities
// are wrong, while IPS is biased.
func TestDoublyRobustWithWrongPropensities(t *testing.T) {
	if testing.Short() {
		t.Skip("quality test: trains and simulates, run without -short")
	}
	data := collect(t, nLog, logEps, 0, 3)
	for i := range data {
		data[i].Probability = 1 // wrong: the logger mixed in exploration
	}
	exact := RewardModel(func(x []float64, a int) float64 { return expectedReward(x, a) })
	tr := truths(t)

	dr, err := DR(data, bestPolicy, exact, Options{Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(dr.Value-tr.best) > 0.02 {
		t.Fatalf("DR with an exact model and wrong propensities: %.4f, true %.4f", dr.Value, tr.best)
	}
	ips, err := IPS(data, bestPolicy, Options{Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ips.Value-tr.best) < 0.05 {
		t.Fatalf("IPS with wrong propensities happened to be right (%.4f): the test does not separate the estimators", ips.Value)
	}
}

func TestLoggingPolicyAsTargetGivesPlainMean(t *testing.T) {
	data := collect(t, 2000, logEps, noise, 4)
	est, err := IPS(data, logger(logEps), Options{Seed: 4})
	if err != nil {
		t.Fatal(err)
	}
	mean := 0.0
	for _, x := range data {
		mean += x.Reward
	}
	mean /= float64(len(data))
	if math.Abs(est.Value-mean) > 1e-9 {
		t.Fatalf("IPS of the logging policy = %v, plain mean = %v", est.Value, mean)
	}
	if math.Abs(est.ESS-float64(len(data))) > 1e-6 {
		t.Fatalf("ESS = %v for identical policies, want %d", est.ESS, len(data))
	}
}

// TestEffectiveSampleSize checks the diagnostic: identical policies use every
// record, a spread-out target loses records to small weights and a target
// that puts all its mass on the best action keeps only the records it would
// have chosen.
func TestEffectiveSampleSize(t *testing.T) {
	data := collect(t, nLog, logEps, noise, 5)
	same, _ := IPS(data, logger(logEps), Options{Bootstrap: 10})
	uni, _ := IPS(data, uniformPolicy, Options{Bootstrap: 10})
	best, _ := IPS(data, bestPolicy, Options{Bootstrap: 10})
	if same.ESS < 0.999*float64(nLog) {
		t.Fatalf("ESS of identical policies = %.0f, want %d", same.ESS, nLog)
	}
	if uni.ESS >= same.ESS || best.ESS >= same.ESS {
		t.Fatalf("ESS should fall for other targets: same %.0f, uniform %.0f, best %.0f",
			same.ESS, uni.ESS, best.ESS)
	}
	for _, e := range []Estimate{uni, best} {
		if e.ESS <= 0 || e.ESS > float64(nLog) {
			t.Fatalf("ESS %v out of range", e.ESS)
		}
	}
}

func TestMaxWeightClipsAndRaisesESS(t *testing.T) {
	data := collect(t, nLog, logEps, noise, 6)
	raw, _ := IPS(data, uniformPolicy, Options{Bootstrap: 10})
	clipped, err := IPS(data, uniformPolicy, Options{Bootstrap: 10, MaxWeight: 1})
	if err != nil {
		t.Fatal(err)
	}
	// The uniform target weighs the rare actions by 0.25/0.05 = 5. Clipping at
	// 1 makes those weights 1, so the effective sample size grows.
	if clipped.ESS <= raw.ESS {
		t.Fatalf("clipping did not raise the effective sample size: %.1f vs %.1f", clipped.ESS, raw.ESS)
	}
}

func TestNoOverlapIsAnError(t *testing.T) {
	// A deterministic logger that always plays action 0 gives the target policy
	// that plays action 3 no weight at all.
	var data []transition.Transition
	for i := range 50 {
		data = append(data, transition.Transition{
			State: []float64{float64(i)}, Action: []float64{0}, Reward: 1, NextState: []float64{0},
			Done: true, Probability: 1,
		})
	}
	always3 := func([]float64) []float64 { return []float64{0, 0, 0, 1} }
	if _, err := SNIPS(data, always3, Options{}); err == nil {
		t.Fatal("SNIPS without any overlap returned no error")
	}
	if _, err := IPS(data, always3, Options{}); err == nil {
		t.Fatal("IPS without any overlap returned no error")
	}
	if _, err := DR(data, always3, func([]float64, int) float64 { return 0 }, Options{}); err == nil {
		t.Fatal("DR without any overlap returned no error")
	}
}

func TestBootstrapIsReproducibleAndNarrowsWithData(t *testing.T) {
	small := collect(t, 1000, logEps, noise, 7)
	large := collect(t, 20000, logEps, noise, 7)
	a, _ := SNIPS(small, uniformPolicy, Options{Seed: 9})
	b, _ := SNIPS(small, uniformPolicy, Options{Seed: 9})
	if a != b {
		t.Fatalf("same seed, different intervals: %+v vs %+v", a, b)
	}
	c, _ := SNIPS(large, uniformPolicy, Options{Seed: 9})
	if (c.High - c.Low) >= (a.High - a.Low) {
		t.Fatalf("interval did not narrow: %.4f with 1000 records, %.4f with 20000",
			a.High-a.Low, c.High-c.Low)
	}
}

func TestEstimateContains(t *testing.T) {
	e := Estimate{Low: 1, High: 2}
	if !e.Contains(1) || !e.Contains(2) || e.Contains(2.1) {
		t.Fatal("Contains wrong at the bounds")
	}
}

func TestEstimatorValidation(t *testing.T) {
	data := collect(t, 100, logEps, noise, 8)
	cases := map[string]func() error{
		"no data": func() error { _, err := IPS(nil, uniformPolicy, Options{}); return err },
		"no target": func() error {
			_, err := IPS(data, nil, Options{})
			return err
		},
		"negative MaxWeight": func() error {
			_, err := IPS(data, uniformPolicy, Options{MaxWeight: -1})
			return err
		},
		"NaN MaxWeight": func() error {
			_, err := IPS(data, uniformPolicy, Options{MaxWeight: math.NaN()})
			return err
		},
		"negative bootstrap": func() error {
			_, err := IPS(data, uniformPolicy, Options{Bootstrap: -5})
			return err
		},
		"nil model": func() error {
			_, err := DR(data, uniformPolicy, nil, Options{})
			return err
		},
		"empty target": func() error {
			_, err := IPS(data, func([]float64) []float64 { return nil }, Options{})
			return err
		},
		"target changes size": func() error {
			n := 0
			_, err := IPS(data, func([]float64) []float64 {
				n++
				if n > 1 {
					return []float64{1, 0}
				}
				return []float64{0.25, 0.25, 0.25, 0.25}
			}, Options{})
			return err
		},
		"probabilities do not sum to one": func() error {
			_, err := IPS(data, func([]float64) []float64 { return []float64{0.5, 0.2, 0, 0} }, Options{})
			return err
		},
		"negative target probability": func() error {
			_, err := IPS(data, func([]float64) []float64 { return []float64{-0.5, 1.5, 0, 0} }, Options{})
			return err
		},
		"logged probability zero": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].Probability = 0
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"action two values": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].Action = []float64{0, 1}
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"action not integer": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].Action = []float64{1.5}
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"action out of range": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].Action = []float64{9}
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"NaN reward": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].Reward = math.NaN()
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"NaN state": func() error {
			bad := append([]transition.Transition(nil), data...)
			bad[3].State = []float64{math.NaN(), 0, 0}
			_, err := IPS(bad, uniformPolicy, Options{})
			return err
		},
		"zero actions in target": func() error {
			_, err := IPS(data, func([]float64) []float64 { return []float64{} }, Options{})
			return err
		},
	}
	for name, f := range cases {
		if err := f(); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := FitRewardModel(nil, 2, 1); err == nil {
		t.Error("FitRewardModel without data accepted")
	}
	if _, err := FitRewardModel(data, 0, 1); err == nil {
		t.Error("FitRewardModel without actions accepted")
	}
	if _, err := FitRewardModel(data, numActions, -1); err == nil {
		t.Error("FitRewardModel with negative lambda accepted")
	}
	if _, err := FitRewardModel([]transition.Transition{{State: []float64{1}, Action: []float64{9}}}, 2, 1); err == nil {
		t.Error("FitRewardModel with an action out of range accepted")
	}
}

func TestFitRewardModelPredictsAndIgnoresUnknownActions(t *testing.T) {
	data := collect(t, 5000, logEps, 0, 10)
	model, err := FitRewardModel(data, numActions, 1e-6)
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.3, -0.4, 0.8}
	for a := range numActions {
		if got, want := model(x, a), expectedReward(x, a); math.Abs(got-want) > 0.02 {
			t.Errorf("action %d: model %.4f, truth %.4f", a, got, want)
		}
	}
	if model(x, -1) != 0 || model(x, numActions) != 0 {
		t.Error("actions outside the range should predict zero")
	}
	// An action that never appears in the data predicts zero.
	onlyZero := []transition.Transition{{State: []float64{1, 0}, Action: []float64{0}, Reward: 3, Probability: 1}}
	m2, _ := FitRewardModel(onlyZero, 2, 1e-6)
	if m2([]float64{1, 0}, 1) != 0 {
		t.Error("unseen action should predict zero")
	}
}

func TestErrorsNameTheRecord(t *testing.T) {
	data := collect(t, 10, logEps, noise, 11)
	data[7].Probability = 2
	_, err := IPS(data, uniformPolicy, Options{})
	if err == nil || !strings.Contains(err.Error(), "record 7") {
		t.Fatalf("error = %v, want one naming record 7", err)
	}
}
