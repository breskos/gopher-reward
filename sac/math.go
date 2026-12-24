package sac

import "math"

// Bounds of the log standard deviation of the policy. Outside them the value is
// clamped and its gradient is zero, which keeps the policy from collapsing or
// spreading without limit.
const (
	logStdMin = -5.0
	logStdMax = 2.0
)

var log2Pi = math.Log(2 * math.Pi)

// clampLogStd clamps a raw log standard deviation to its bounds. It reports
// whether the value was inside them, which decides whether gradients pass.
func clampLogStd(v float64) (float64, bool) {
	switch {
	case v < logStdMin:
		return logStdMin, false
	case v > logStdMax:
		return logStdMax, false
	}
	return v, true
}

// softplus returns log(1 + e^x) without overflow.
func softplus(x float64) float64 {
	if x > 0 {
		return x + math.Log1p(math.Exp(-x))
	}
	return math.Log1p(math.Exp(x))
}

// logOneMinusTanhSq returns log(1 − tanh² u) = 2(log 2 − u − softplus(−2u)),
// the correction of a tanh-squashed Gaussian. It is stable for large |u|.
func logOneMinusTanhSq(u float64) float64 {
	return 2 * (math.Ln2 - u - softplus(-2*u))
}

// squash turns the actor output y (means, then raw log standard deviations)
// and the noise eps into an action in the box center ± scale, the pre-squash
// value u, and the log density of the action. The output has 2·d values for d
// action dimensions.
func squash(y, eps, center, scale []float64) (a, u []float64, logp float64) {
	d := len(eps)
	a = make([]float64, d)
	u = make([]float64, d)
	logp = squashInto(a, u, y, eps, center, scale)
	return a, u, logp
}

// squashInto is squash with the action and the pre-squash value written to a and
// u, which must hold len(eps) values each. It returns the log density.
func squashInto(a, u, y, eps, center, scale []float64) (logp float64) {
	d := len(eps)
	for j := range d {
		ls, _ := clampLogStd(y[d+j])
		u[j] = y[j] + math.Exp(ls)*eps[j]
		a[j] = center[j] + scale[j]*math.Tanh(u[j])
		logp += -0.5*eps[j]*eps[j] - ls - 0.5*log2Pi - logOneMinusTanhSq(u[j]) - math.Log(scale[j])
	}
	return logp
}

// actorLoss is the loss of the actor on one sample, alpha·log π(a|s) − Q(s, a),
// with the critic replaced by its linear model Q(s, a) = dq·a around the
// sampled action. It is the function that actorGrad differentiates.
func actorLoss(y, eps, dq, center, scale []float64, alpha float64) float64 {
	a, _, logp := squash(y, eps, center, scale)
	q := 0.0
	for j := range a {
		q += dq[j] * a[j]
	}
	return alpha*logp - q
}

// actorGrad writes the gradient of actorLoss with respect to the actor output y
// into dz. Means and raw log standard deviations are the two halves of y.
func actorGrad(y, eps, dq, scale []float64, alpha float64, dz []float64) {
	d := len(eps)
	for j := range d {
		ls, inside := clampLogStd(y[d+j])
		sigma := math.Exp(ls)
		u := y[j] + sigma*eps[j]
		t := math.Tanh(u)
		// dL/du: the entropy term pulls u towards 0 through the tanh correction,
		// and the critic term follows dQ/da through a = scale·tanh(u).
		dldu := alpha*2*t - dq[j]*scale[j]*(1-t*t)
		dz[j] = dldu
		if inside {
			dz[d+j] = -alpha + dldu*sigma*eps[j]
		} else {
			dz[d+j] = 0
		}
	}
}

// scalarAdam is Adam for one number, used for the log temperature.
type scalarAdam struct {
	m, v float64
	t    int
}

// step moves x against the gradient g with learning rate lr.
func (a *scalarAdam) step(x, g, lr float64) float64 {
	const beta1, beta2, eps = 0.9, 0.999, 1e-8
	a.t++
	a.m = beta1*a.m + (1-beta1)*g
	a.v = beta2*a.v + (1-beta2)*g*g
	mhat := a.m / (1 - math.Pow(beta1, float64(a.t)))
	vhat := a.v / (1 - math.Pow(beta2, float64(a.t)))
	return x - lr*mhat/(math.Sqrt(vhat)+eps)
}
