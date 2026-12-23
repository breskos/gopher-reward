package pg

import (
	"math"
	"testing"

	"github.com/breskos/gopher-reward/rollout"
)

// gaussianLossAt is the loss of one step as a function of the actor output y.
func gaussianLossAt(m Method, y, a []float64, adv, oldLogp, eps, beta float64) float64 {
	h := &polHead{steps: []rollout.Step{{Vector: a, LogProb: oldLogp}}, adv: []float64{adv}, method: m, eps: eps, dim: len(a)}
	return h.grad(0, y, make([]float64, len(y)), beta)
}

func TestGaussianLogDensityMatchesTheFormula(t *testing.T) {
	// Standard normal at zero: −½·log(2π).
	if got, want := gaussianLogp([]float64{0, 0}, []float64{0}, 1), -0.5*log2Pi; math.Abs(got-want) > 1e-12 {
		t.Fatalf("log-density at the mean = %v, want %v", got, want)
	}
	// Mean 1, log std log(2): the point 3 is 1 standard deviation away.
	got := gaussianLogp([]float64{1, math.Log(2)}, []float64{3}, 1)
	want := -0.5 - math.Log(2) - 0.5*log2Pi
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("log-density = %v, want %v", got, want)
	}
	// Entropy of the standard normal: ½·log(2πe).
	if got, want := gaussianEntropy([]float64{0, 0}, 1), 0.5*(log2Pi+1); math.Abs(got-want) > 1e-12 {
		t.Fatalf("entropy = %v, want %v", got, want)
	}
}

func TestGaussianGradientMatchesNumeric(t *testing.T) {
	cases := []struct {
		name string
		m    Method
		y    []float64 // means, then log standard deviations
		a    []float64
		adv  float64
		old  float64
		beta float64
	}{
		{"a2c positive advantage", A2C, []float64{0.3, -0.2, 0.1, -0.4}, []float64{0.7, -0.5}, 1.2, 0, 0},
		{"a2c negative advantage with entropy", A2C, []float64{0.3, -0.2, 0.1, -0.4}, []float64{-0.1, 0.4}, -0.8, 0, 0.05},
		{"ppo inside the clip", PPO, []float64{0.1, 0.2, -0.3, 0.5}, []float64{0.2, 0.3}, 0.9, -1.0, 0.01},
		{"ppo clipped on the advantage side", PPO, []float64{0.1, 0.2, -0.3, 0.5}, []float64{2.5, 0.3}, 0.9, -2.5, 0.01},
		{"ppo clipped against the advantage", PPO, []float64{0.1, 0.2, -0.3, 0.5}, []float64{2.5, 0.3}, -0.9, -2.5, 0.01},
	}
	const h = 1e-6
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			// The old log-probability enters the PPO ratio exp(log π − old).
			head := &polHead{steps: []rollout.Step{{Vector: c.a, LogProb: c.old}}, adv: []float64{c.adv}, method: c.m, eps: 0.2, dim: len(c.a)}
			dz := make([]float64, len(c.y))
			head.grad(0, c.y, dz, c.beta)
			for i := range c.y {
				up := append([]float64(nil), c.y...)
				down := append([]float64(nil), c.y...)
				up[i] += h
				down[i] -= h
				want := (gaussianLossAt(c.m, up, c.a, c.adv, c.old, 0.2, c.beta) -
					gaussianLossAt(c.m, down, c.a, c.adv, c.old, 0.2, c.beta)) / (2 * h)
				if math.Abs(dz[i]-want) > 1e-5*math.Max(1, math.Abs(want)) {
					t.Fatalf("dz[%d] = %v, numeric %v (dz %v)", i, dz[i], want, dz)
				}
			}
		})
	}
}

func TestGaussianGradientStopsAtTheLogStdBounds(t *testing.T) {
	// A log std above the range is clamped: its gradient is zero.
	y := []float64{0, logStdMax + 1}
	head := &polHead{steps: []rollout.Step{{Vector: []float64{0.5}, LogProb: 0}}, adv: []float64{1}, method: A2C, dim: 1}
	dz := make([]float64, 2)
	head.grad(0, y, dz, 0.1)
	if dz[1] != 0 {
		t.Fatalf("gradient of a clamped log std = %v, want 0", dz[1])
	}
}
