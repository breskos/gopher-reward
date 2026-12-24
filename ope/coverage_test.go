package ope

import (
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

// deterministicTarget plays action 0 in states with x[0] = 0 and action 1 otherwise,
// so records logged with action 0 in the other states have zero target weight.
func deterministicTarget(x []float64) []float64 {
	if x[0] == 0 {
		return []float64{0, 1}
	}
	return []float64{1, 0}
}

func TestEstimatorsRejectBadData(t *testing.T) {
	bad := []transition.Transition{{State: []float64{0}, Action: []float64{0}, Reward: math.NaN(), Probability: 0.5}}
	if _, err := SNIPS(bad, deterministicTarget, Options{}); err == nil {
		t.Error("SNIPS accepted a NaN reward")
	}
	if _, err := DR(bad, deterministicTarget, func([]float64, int) float64 { return 0 }, Options{}); err == nil {
		t.Error("DR accepted a NaN reward")
	}
	if _, err := IPS(bad, deterministicTarget, Options{}); err == nil {
		t.Error("IPS accepted a NaN reward")
	}
}

func TestRewardModelOfAWrongSizeContextIsZero(t *testing.T) {
	data := []transition.Transition{
		{State: []float64{0, 1}, Action: []float64{0}, Reward: 1, Probability: 0.5},
		{State: []float64{1, 0}, Action: []float64{1}, Reward: 0, Probability: 0.5},
	}
	model, err := FitRewardModel(data, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	if v := model([]float64{1}, 0); v != 0 {
		t.Errorf("model on a context of the wrong size = %v, want 0", v)
	}
}

func TestSelfNormalizedBootstrapSkipsUndefinedResamples(t *testing.T) {
	// Record 0 has zero target weight, so a resample that holds only record 0
	// has a zero denominator; its bootstrap value is undefined and dropped.
	data := []transition.Transition{
		{State: []float64{0}, Action: []float64{0}, Reward: 1, Probability: 0.5},
		{State: []float64{1}, Action: []float64{0}, Reward: 1, Probability: 0.5},
	}
	est, err := SNIPS(data, deterministicTarget, Options{Bootstrap: 200, Seed: 9})
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(est.Low) || math.IsNaN(est.High) || est.Low > est.High {
		t.Fatalf("interval [%v, %v] is not defined", est.Low, est.High)
	}
}

func TestBootstrapWithoutValidEstimatesIsAnError(t *testing.T) {
	// One record in fifty carries all the weight, so a single resample usually misses it.
	// The first seed whose resample misses it reports the error.
	data := make([]transition.Transition, 50)
	for i := range data {
		data[i] = transition.Transition{State: []float64{0}, Action: []float64{0}, Reward: 1, Probability: 0.5}
	}
	data[49] = transition.Transition{State: []float64{1}, Action: []float64{0}, Reward: 1, Probability: 0.5}
	found := false
	for seed := uint64(0); seed < 2000 && !found; seed++ {
		_, err := SNIPS(data, deterministicTarget, Options{Bootstrap: 1, Seed: seed})
		if err != nil {
			if !strings.Contains(err.Error(), "no valid estimates") {
				t.Fatalf("seed %d: unexpected error %v", seed, err)
			}
			found = true
		}
	}
	if !found {
		t.Fatal("no seed produced an empty bootstrap")
	}
}

func TestFitRewardModelRejectsMixedStateSizes(t *testing.T) {
	data := []transition.Transition{
		{State: []float64{0, 1}, Action: []float64{0}, Reward: 1, Probability: 0.5},
		{State: []float64{1}, Action: []float64{0}, Reward: 0, Probability: 0.5},
	}
	if _, err := FitRewardModel(data, 2, 1); err == nil {
		t.Error("states of different sizes accepted")
	}
}
