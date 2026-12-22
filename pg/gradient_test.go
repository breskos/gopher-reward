package pg

import (
	"math"
	"testing"
)

// softmax returns the probabilities of the logits z.
func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	p := make([]float64, len(z))
	sum := 0.0
	for i, v := range z {
		p[i] = math.Exp(v - m)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

// lossAt returns the loss of one step as a function of the logits.
func lossAt(m Method, z []float64, a int, adv, oldLogp, eps, beta float64) float64 {
	dummy := make([]float64, len(z))
	return policyGradient(m, softmax(z), a, adv, oldLogp, eps, beta, dummy)
}

// numericGradient differentiates lossAt with central differences.
func numericGradient(m Method, z []float64, a int, adv, oldLogp, eps, beta float64) []float64 {
	const h = 1e-6
	g := make([]float64, len(z))
	for i := range z {
		up := append([]float64(nil), z...)
		down := append([]float64(nil), z...)
		up[i] += h
		down[i] -= h
		g[i] = (lossAt(m, up, a, adv, oldLogp, eps, beta) - lossAt(m, down, a, adv, oldLogp, eps, beta)) / (2 * h)
	}
	return g
}

func analyticGradient(m Method, z []float64, a int, adv, oldLogp, eps, beta float64) []float64 {
	dz := make([]float64, len(z))
	policyGradient(m, softmax(z), a, adv, oldLogp, eps, beta, dz)
	return dz
}

func checkGradient(t *testing.T, name string, m Method, z []float64, a int, adv, oldLogp, eps, beta float64) {
	t.Helper()
	want := numericGradient(m, z, a, adv, oldLogp, eps, beta)
	got := analyticGradient(m, z, a, adv, oldLogp, eps, beta)
	for i := range got {
		if math.Abs(got[i]-want[i]) > 1e-6*math.Max(1, math.Abs(want[i])) {
			t.Fatalf("%s: dz = %v, numeric %v", name, got, want)
		}
	}
}

func TestA2CGradientMatchesNumeric(t *testing.T) {
	cases := []struct {
		name string
		z    []float64
		a    int
		adv  float64
		beta float64
	}{
		{"positive advantage", []float64{0.2, -0.4, 1.1}, 2, 1.5, 0},
		{"negative advantage", []float64{0.2, -0.4, 1.1}, 0, -0.7, 0},
		{"entropy only", []float64{0.2, -0.4, 1.1}, 1, 0, 0.3},
		{"advantage with entropy", []float64{-1, 0.5, 0.5, 2}, 3, 0.9, 0.05},
	}
	for _, c := range cases {
		// For A2C the old log-probability plays no role.
		checkGradient(t, c.name, A2C, c.z, c.a, c.adv, 0, 0.2, c.beta)
	}
}

func TestPPOGradientMatchesNumericInsideTheRange(t *testing.T) {
	z := []float64{0.3, -0.2, 0.8}
	const eps = 0.2
	for _, c := range []struct {
		name string
		a    int
		adv  float64
	}{
		{"positive advantage", 2, 1.2},
		{"negative advantage", 1, -0.8},
	} {
		// The old log-probability is chosen so that the ratio is 1.05, inside
		// [0.8, 1.2].
		p := softmax(z)
		oldLogp := math.Log(p[c.a]) - math.Log(1.05)
		checkGradient(t, c.name, PPO, z, c.a, c.adv, oldLogp, eps, 0.01)
	}
}

// Outside the clipping range the policy term has no gradient in the direction
// the advantage pushes, so only the entropy term remains.
func TestPPOClippedTermHasNoPolicyGradient(t *testing.T) {
	z := []float64{0.3, -0.2, 0.8}
	const eps = 0.2
	p := softmax(z)
	a := 2

	// Positive advantage, ratio above 1+eps: the clipped term wins.
	oldHigh := math.Log(p[a]) - math.Log(1.5)
	dz := analyticGradient(PPO, z, a, 1, oldHigh, eps, 0)
	for i, v := range dz {
		if v != 0 {
			t.Fatalf("clipped (ratio 1.5, advantage +1) gradient[%d] = %v, want 0", i, v)
		}
	}
	// Negative advantage, ratio below 1-eps: the clipped term wins.
	oldLow := math.Log(p[a]) - math.Log(0.5)
	dz = analyticGradient(PPO, z, a, -1, oldLow, eps, 0)
	for i, v := range dz {
		if v != 0 {
			t.Fatalf("clipped (ratio 0.5, advantage -1) gradient[%d] = %v, want 0", i, v)
		}
	}
	// The other two cases are still pushed: positive advantage below the range
	// and negative advantage above it.
	oldLowPos := math.Log(p[a]) - math.Log(0.5)
	checkGradient(t, "ratio 0.5, advantage +1", PPO, z, a, 1, oldLowPos, eps, 0)
	oldHighNeg := math.Log(p[a]) - math.Log(1.5)
	checkGradient(t, "ratio 1.5, advantage -1", PPO, z, a, -1, oldHighNeg, eps, 0)
}

// The entropy bonus pushes a distribution towards uniform.
func TestEntropyGradientPointsTowardsUniform(t *testing.T) {
	z := []float64{3, 0, 0}
	dz := analyticGradient(A2C, z, 0, 0, 0, 0.2, 1)
	// Gradient descent on the loss −H raises the entropy: the descent step −dz
	// must move the sharp logit down relative to the flat ones.
	if !(dz[0] > 0 && dz[1] < 0 && dz[2] < 0) {
		t.Fatalf("entropy gradient %v does not flatten the distribution", dz)
	}
}

func TestEntropyOfUniformIsLogN(t *testing.T) {
	p := []float64{0.25, 0.25, 0.25, 0.25}
	if math.Abs(entropy(p)-math.Log(4)) > 1e-12 {
		t.Fatalf("entropy = %v, want ln 4", entropy(p))
	}
}
