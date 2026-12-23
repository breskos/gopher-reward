package recurrent

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// The log-density of a Gaussian and its derivatives: with z = (a − μ)/σ, the
// derivative with respect to μ is z/σ and with respect to log σ is z² − 1.
func TestGaussLogProbDerivatives(t *testing.T) {
	a := []float64{0.3, -1.2}
	mu := []float64{-0.1, 0.4}
	logStd := []float64{0.2, -0.5}
	const h = 1e-6
	for j := range a {
		sigma := math.Exp(logStd[j])
		z := (a[j] - mu[j]) / sigma

		muP := append([]float64(nil), mu...)
		muM := append([]float64(nil), mu...)
		muP[j] += h
		muM[j] -= h
		numMu := (gaussLogProb(a, muP, logStd) - gaussLogProb(a, muM, logStd)) / (2 * h)
		if math.Abs(numMu-z/sigma) > 1e-6 {
			t.Fatalf("dimension %d: d/dμ %g, want %g", j, numMu, z/sigma)
		}

		sP := append([]float64(nil), logStd...)
		sM := append([]float64(nil), logStd...)
		sP[j] += h
		sM[j] -= h
		numS := (gaussLogProb(a, mu, sP) - gaussLogProb(a, mu, sM)) / (2 * h)
		if math.Abs(numS-(z*z-1)) > 1e-6 {
			t.Fatalf("dimension %d: d/dlogσ %g, want %g", j, numS, z*z-1)
		}
	}
}

// The gradient of the Gaussian policy through a recurrent cell is the one of the
// discrete case with the same machinery: the first update changes the means and
// the deviations, and the policy stays finite.
func TestGaussianTrainingStaysFinite(t *testing.T) {
	e, err := envs.NewDelayedTarget(3)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), e, Config{TotalSteps: 2000, Hidden: 8, EpisodesPerUpdate: 4, Seed: 2, Cell: "lstm"})
	if err != nil {
		t.Fatal(err)
	}
	if len(res.LogStd) != 1 || res.Low[0] != -1 || res.High[0] != 1 {
		t.Fatalf("result box %v..%v with %d deviations", res.Low, res.High, len(res.LogStd))
	}
	for _, v := range res.LogStd {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatal("log deviation is not finite")
		}
	}
	mean, err := Evaluate(e, res.Policy, 20, 1001)
	if err != nil {
		t.Fatal(err)
	}
	if math.IsNaN(mean) {
		t.Fatal("evaluation returned NaN")
	}
}

// The memory task with continuous answers: the cue is shown at the first step and
// the answer is due at the decision. A recurrent Gaussian policy answers the cue
// from its state; without memory the best answer on average is 0 and the mean
// return is −1 for the answer 0 (blind play averages −4/3).
func TestRecurrentGaussianAnswersTheTargetCue(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	for _, cell := range []string{"gru", "lstm"} {
		t.Run(cell, func(t *testing.T) {
			t.Parallel()
			e, err := envs.NewDelayedTarget(5)
			if err != nil {
				t.Fatal(err)
			}
			res, err := Train(context.Background(), e, Config{TotalSteps: 150_000, Cell: cell, Seed: 1})
			if err != nil {
				t.Fatal(err)
			}
			mean, err := Evaluate(e, res.Policy, 500, 1001)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: mean return %.3f over 500 episodes after %d steps (blind 0 scores -1)", cell, mean, res.Steps)
			if mean < -0.1 {
				t.Fatalf("%s reaches %.3f, want at least -0.1", cell, mean)
			}
		})
	}
}
