package async

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

// The bounds of the log standard deviation, as in package pg: outside them the
// output is clamped and gets no gradient.
const (
	logStdMin = -5.0
	logStdMax = 2.0
	log2Pi    = 1.8378770664093453 // log(2π)
)

func clampLogStd(s float64) float64 {
	return math.Min(math.Max(s, logStdMin), logStdMax)
}

// sampleGaussian draws an action from the Gaussian with mean y[:d] and log
// standard deviation y[d:], d = len(y)/2.
func sampleGaussian(rng *rand.Rand, y []float64) []float64 {
	d := len(y) / 2
	a := make([]float64, d)
	for j := range d {
		a[j] = y[j] + math.Exp(clampLogStd(y[d+j]))*rng.NormFloat64()
	}
	return a
}

// gaussianLogp returns the log-density of a under the Gaussian of y.
func gaussianLogp(y, a []float64) float64 {
	d := len(y) / 2
	lp := 0.0
	for j := range d {
		sc := clampLogStd(y[d+j])
		z := (a[j] - y[j]) * math.Exp(-sc)
		lp += -0.5*z*z - sc - 0.5*log2Pi
	}
	return lp
}

// gaussianGrad writes to dz the gradient of −adv·log π(a) − β·H(π) with
// respect to y, the mean and the log standard deviation, and returns that loss.
// With z = (a − μ)/σ the log-density has the derivatives z/σ in μ and z² − 1 in
// log σ; the entropy has 1 in log σ.
func gaussianGrad(y, a []float64, adv, beta float64, dz []float64) float64 {
	d := len(y) / 2
	loss := -adv * gaussianLogp(y, a)
	for j := range d {
		s := y[d+j]
		sc := clampLogStd(s)
		loss -= beta * (sc + 0.5*(log2Pi+1))
		inv := math.Exp(-sc)
		z := (a[j] - y[j]) * inv
		dz[j] = -adv * z * inv
		dz[d+j] = 0 // dz is reused between samples
		if s >= logStdMin && s <= logStdMax {
			dz[d+j] = -adv*(z*z-1) - beta
		}
	}
	return loss
}

// clipToBox returns a clipped to the bounds of the box.
func clipToBox(a []float64, b space.Box) []float64 {
	lo, hi := b.Low(), b.High()
	out := make([]float64, len(a))
	for j := range a {
		out[j] = math.Min(math.Max(a[j], lo[j]), hi[j])
	}
	return out
}
