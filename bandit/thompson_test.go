package bandit

import (
	"math"
	"math/rand/v2"
	"testing"
)

// trained returns a Thompson learner that has seen a few hundred records, so
// the posteriors differ across actions and contexts.
func trained(t *testing.T, cfg Config, scale float64, records int, seed uint64) *Thompson {
	t.Helper()
	ts, err := NewThompson(cfg, scale)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 3))
	for range records {
		x := make([]float64, cfg.Dim)
		for i := range x {
			x[i] = rng.Float64()*2 - 1
		}
		a := rng.IntN(cfg.Actions)
		// Action a pays a different linear function of x.
		reward := float64(a+1)*x[0] - float64(cfg.Actions-a)*x[cfg.Dim-1] + 0.2*rng.NormFloat64()
		if err := ts.Update(x, a, reward); err != nil {
			t.Fatal(err)
		}
	}
	return ts
}

// posteriorMoments returns the mean and standard deviation of every action's
// score in x, as the quadrature uses them.
func posteriorMoments(t *testing.T, ts *Thompson, x []float64) (mu, sd []float64) {
	t.Helper()
	for _, m := range ts.models {
		mean, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		v, err := m.Variance(x)
		if err != nil {
			t.Fatal(err)
		}
		mu = append(mu, mean)
		sd = append(sd, ts.scale*math.Sqrt(v))
	}
	return mu, sd
}

// cholesky returns L with A = L·Lᵀ for a symmetric positive definite d×d matrix.
func cholesky(a []float64, d int) []float64 {
	l := make([]float64, d*d)
	for i := range d {
		for j := 0; j <= i; j++ {
			s := a[i*d+j]
			for k := range j {
				s -= l[i*d+k] * l[j*d+k]
			}
			if i == j {
				l[i*d+i] = math.Sqrt(s)
			} else {
				l[i*d+j] = s / l[j*d+j]
			}
		}
	}
	return l
}

// monteCarlo estimates the probabilities by drawing the coefficients of every
// action from their true Gaussian posterior N(θ_a, scale²·A_a⁻¹), with no
// assumption about how the scores combine. It is the reference for the
// quadrature.
func monteCarlo(t *testing.T, ts *Thompson, x []float64, draws int, seed uint64) []float64 {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 11))
	d := ts.dim
	chols := make([][]float64, len(ts.models))
	thetas := make([][]float64, len(ts.models))
	for a, m := range ts.models {
		chols[a] = cholesky(m.Inverse(), d)
		thetas[a] = m.Theta()
	}
	counts := make([]float64, len(ts.models))
	z := make([]float64, d)
	for range draws {
		best, bestScore := 0, math.Inf(-1)
		for a := range ts.models {
			for i := range z {
				z[i] = rng.NormFloat64()
			}
			score := 0.0
			for i := range d {
				theta := thetas[a][i]
				for j := 0; j <= i; j++ {
					theta += ts.scale * chols[a][i*d+j] * z[j]
				}
				score += theta * x[i]
			}
			if score > bestScore {
				best, bestScore = a, score
			}
		}
		counts[best]++
	}
	for a := range counts {
		counts[a] /= float64(draws)
	}
	return counts
}

// TestTwoActionsMatchClosedForm checks the quadrature against the normal
// distribution: for two actions P(a wins) = Φ((μ_a - μ_b)/√(σ_a² + σ_b²)).
func TestTwoActionsMatchClosedForm(t *testing.T) {
	ts := trained(t, Config{Actions: 2, Dim: 3, Seed: 1}, 0.8, 300, 1)
	rng := rand.New(rand.NewPCG(2, 2))
	for range 50 {
		x := []float64{rng.Float64()*2 - 1, rng.Float64()*2 - 1, rng.Float64()*2 - 1}
		mu, sd := posteriorMoments(t, ts, x)
		want := normalCDF((mu[0] - mu[1]) / math.Sqrt(sd[0]*sd[0]+sd[1]*sd[1]))
		got, err := ts.Probabilities(x)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(got[0]-want) > 1e-6 {
			t.Fatalf("P(action 0) = %.9f, closed form %.9f", got[0], want)
		}
	}
}

// TestQuadratureMatchesMonteCarlo compares the probabilities with a Monte Carlo
// estimate from the true posterior of the coefficients, with three actions.
func TestQuadratureMatchesMonteCarlo(t *testing.T) {
	if testing.Short() {
		t.Skip("Monte Carlo reference with a million draws")
	}
	ts := trained(t, Config{Actions: 3, Dim: 3, Seed: 2}, 1, 400, 2)
	for i, x := range [][]float64{{0.9, -0.4, 0.2}, {-0.3, 0.7, -0.9}, {0.1, 0.1, 0.1}} {
		exact, err := ts.Probabilities(x)
		if err != nil {
			t.Fatal(err)
		}
		mc := monteCarlo(t, ts, x, 1_000_000, uint64(40+i))
		for a := range exact {
			// Monte Carlo error at 10⁶ draws is at most 5·10⁻⁴.
			if math.Abs(exact[a]-mc[a]) > 3e-3 {
				t.Fatalf("context %d action %d: quadrature %.5f, Monte Carlo %.5f", i, a, exact[a], mc[a])
			}
		}
	}
}

func TestActFollowsTheProbabilities(t *testing.T) {
	ts := trained(t, Config{Actions: 3, Dim: 3, Seed: 3}, 1, 200, 3)
	x := []float64{0.5, 0.5, -0.5}
	probs, err := ts.Probabilities(x)
	if err != nil {
		t.Fatal(err)
	}
	const n = 50_000
	counts := make([]float64, 3)
	for range n {
		c, err := ts.Act(x)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(c.Probability-probs[c.Action]) > 1e-12 {
			t.Fatalf("logged probability %v for action %d, distribution says %v",
				c.Probability, c.Action, probs[c.Action])
		}
		counts[c.Action]++
	}
	for a := range counts {
		if got := counts[a] / n; math.Abs(got-probs[a]) > 0.01 {
			t.Fatalf("action %d chosen %.4f of the time, probability %.4f", a, got, probs[a])
		}
	}
}

func TestProbabilitiesAreDeterministicAndDistributions(t *testing.T) {
	ts := trained(t, Config{Actions: 4, Dim: 3, Seed: 4}, 1, 100, 4)
	x := []float64{0.2, -0.6, 0.9}
	first, err := ts.Probabilities(x)
	if err != nil {
		t.Fatal(err)
	}
	second, _ := ts.Probabilities(x)
	sum := 0.0
	for a := range first {
		if first[a] != second[a] {
			t.Fatalf("repeated call differs: %v vs %v", first, second)
		}
		if !(first[a] > 0 && first[a] <= 1) {
			t.Fatalf("probability %v of action %d outside (0, 1]", first[a], a)
		}
		sum += first[a]
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("probabilities sum to %v", sum)
	}
}

func TestProbabilityRisesWithMeanScore(t *testing.T) {
	ts, _ := NewThompson(Config{Actions: 2, Dim: 1}, 1)
	x := []float64{1}
	for range 200 {
		_ = ts.Update(x, 0, 0)
		_ = ts.Update(x, 1, 0.5)
	}
	p, _ := ts.Probabilities(x)
	if p[1] <= p[0] {
		t.Fatalf("the action with the higher mean should win more often: %v", p)
	}
}

func TestScaleControlsExploration(t *testing.T) {
	x := []float64{1, 0.5, -0.5}
	narrow := trained(t, Config{Actions: 3, Dim: 3, Seed: 5}, 0.01, 300, 5)
	wide := trained(t, Config{Actions: 3, Dim: 3, Seed: 5}, 100, 300, 5)
	pn, _ := narrow.Probabilities(x)
	pw, _ := wide.Probabilities(x)
	best := argmax(pn)
	if pn[best] < 0.99 {
		t.Fatalf("a narrow posterior should concentrate on one action: %v", pn)
	}
	for a := range pw {
		if math.Abs(pw[a]-1.0/3) > 0.05 {
			t.Fatalf("a wide posterior should be close to uniform: %v", pw)
		}
	}
}

func TestZeroContextIsUniform(t *testing.T) {
	ts := trained(t, Config{Actions: 4, Dim: 2, Seed: 6}, 1, 50, 6)
	p, err := ts.Probabilities([]float64{0, 0})
	if err != nil {
		t.Fatal(err)
	}
	for a := range p {
		if math.Abs(p[a]-0.25) > 1e-9 {
			t.Fatalf("zero context gives %v, want uniform", p)
		}
	}
}

func TestSingleActionAlwaysChosen(t *testing.T) {
	ts, _ := NewThompson(Config{Actions: 1, Dim: 2}, 1)
	c, err := ts.Act([]float64{1, 1})
	if err != nil || c.Action != 0 || math.Abs(c.Probability-1) > 1e-12 {
		t.Fatalf("Act = %+v, %v", c, err)
	}
}

func TestThompsonRejectsBadInput(t *testing.T) {
	ts, _ := NewThompson(Config{Actions: 2, Dim: 2}, 1)
	if _, err := ts.Probabilities([]float64{1}); err == nil {
		t.Error("wrong context length accepted")
	}
	if _, err := ts.Act([]float64{math.NaN(), 0}); err == nil {
		t.Error("NaN context accepted by Act")
	}
}

func BenchmarkThompsonProbabilities(b *testing.B) {
	ts, _ := NewThompson(Config{Actions: 4, Dim: 3, Seed: 1}, 1)
	x := []float64{0.3, -0.2, 0.8}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := ts.Probabilities(x); err != nil {
			b.Fatal(err)
		}
	}
}
