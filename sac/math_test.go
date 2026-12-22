package sac

import (
	"math"
	"testing"
)

// The analytic gradient of the actor loss matches a numerical derivative of
// the loss at several points, including the critic's action gradient.
func TestActorGradMatchesNumerical(t *testing.T) {
	center := []float64{0.5, -1}
	scale := []float64{2, 0.5}
	cases := []struct {
		y, eps, dq []float64
		alpha      float64
	}{
		{[]float64{0.3, -0.2, -0.5, 0.1}, []float64{0.7, -1.2}, []float64{1.5, -0.4}, 0.2},
		{[]float64{-1.5, 2, 0.4, -0.3}, []float64{-0.4, 0.9}, []float64{-2, 3}, 1},
		{[]float64{0, 0, 0, 0}, []float64{1, 1}, []float64{0.1, 0.1}, 0.05},
	}
	const h = 1e-6
	for ci, c := range cases {
		dz := make([]float64, len(c.y))
		actorGrad(c.y, c.eps, c.dq, scale, c.alpha, dz)
		for i := range c.y {
			up := append([]float64(nil), c.y...)
			down := append([]float64(nil), c.y...)
			up[i] += h
			down[i] -= h
			num := (actorLoss(up, c.eps, c.dq, center, scale, c.alpha) - actorLoss(down, c.eps, c.dq, center, scale, c.alpha)) / (2 * h)
			if math.Abs(dz[i]-num) > 1e-6*math.Max(1, math.Abs(num)) {
				t.Errorf("case %d component %d: analytic %v, numerical %v", ci, i, dz[i], num)
			}
		}
	}
}

// A log standard deviation outside its bounds gets no gradient.
func TestActorGradZeroOutsideLogStdBounds(t *testing.T) {
	y := []float64{0.1, 0.2, 10, -10}
	dz := make([]float64, 4)
	actorGrad(y, []float64{0.5, -0.5}, []float64{1, 1}, []float64{1, 1}, 0.3, dz)
	if dz[2] != 0 || dz[3] != 0 {
		t.Fatalf("log-std gradients %v and %v outside the bounds, want 0", dz[2], dz[3])
	}
}

// The log density of a squashed Gaussian integrates to one: a Monte Carlo
// check that log-probabilities are consistent with the sampling.
func TestSquashLogProbNormalizes(t *testing.T) {
	// One dimension on the action range [−1, 1]: the density of the squashed
	// sample must integrate to one over the range.
	y := []float64{0.2, math.Log(0.7)}
	center, scale := []float64{0}, []float64{1}
	const n = 200000
	sum := 0.0
	// Integrate the density over a in (−1, 1) on a grid, using a = tanh(u).
	for i := range n {
		a := -1 + 2*(float64(i)+0.5)/n
		u := math.Atanh(a)
		// The density of a: density of u divided by |da/du| = 1 − a².
		logDensityU := -0.5*((u-y[0])/math.Exp(y[1]))*((u-y[0])/math.Exp(y[1])) - y[1] - 0.5*log2Pi
		density := math.Exp(logDensityU) / (1 - a*a)
		sum += density * 2 / n
	}
	if math.Abs(sum-1) > 1e-3 {
		t.Fatalf("density integrates to %v, want 1", sum)
	}
	// squash must report the same density at a point.
	eps := []float64{(math.Atanh(0.3) - y[0]) / math.Exp(y[1])}
	_, _, logp := squash(y, eps, center, scale)
	want := math.Log(math.Exp(-0.5*eps[0]*eps[0]-y[1]-0.5*log2Pi) / (1 - 0.3*0.3))
	if math.Abs(logp-want) > 1e-9 {
		t.Fatalf("logp %v, want %v", logp, want)
	}
}

func TestSoftplusAndCorrectionStable(t *testing.T) {
	if v := softplus(1000); math.IsInf(v, 0) || math.Abs(v-1000) > 1e-9 {
		t.Errorf("softplus(1000) = %v", v)
	}
	if v := softplus(-1000); v != 0 {
		t.Errorf("softplus(-1000) = %v, want 0", v)
	}
	if v := logOneMinusTanhSq(50); math.IsNaN(v) || math.IsInf(v, 0) {
		t.Errorf("logOneMinusTanhSq(50) = %v", v)
	}
}

func TestClampLogStdBounds(t *testing.T) {
	if v, in := clampLogStd(-9); v != logStdMin || in {
		t.Errorf("below: %v %v", v, in)
	}
	if v, in := clampLogStd(9); v != logStdMax || in {
		t.Errorf("above: %v %v", v, in)
	}
	if v, in := clampLogStd(0); v != 0 || !in {
		t.Errorf("inside: %v %v", v, in)
	}
}

func TestScalarAdamMovesDownhill(t *testing.T) {
	var a scalarAdam
	x := 1.0
	for range 200 {
		x = a.step(x, 2*x, 0.05) // minimize x²
	}
	if math.Abs(x) > 0.1 {
		t.Fatalf("x = %v after 200 steps, want near 0", x)
	}
}
