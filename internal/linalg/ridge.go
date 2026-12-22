// Package linalg holds the small dense linear algebra that the linear models of
// gopher-reward need: a ridge regression that learns one record at a time and
// the Cholesky factor of its covariance for Thompson sampling. It is internal
// because the sizes are small and the API serves only the bandits.
package linalg

import (
	"errors"
	"fmt"
	"math"
)

// Ridge is an online ridge regression on d features. It keeps the inverse of
// A = lambda*I + sum x xᵀ and b = sum r x, so that theta = A⁻¹b, and updates the
// inverse with the Sherman-Morrison formula in O(d²) per record. A Ridge is not
// safe for concurrent use.
type Ridge struct {
	d     int
	inv   []float64 // A⁻¹, row-major d×d, symmetric
	b     []float64
	theta []float64 // cached A⁻¹b
	chol  []float64 // cached Cholesky factor L of A⁻¹, A⁻¹ = L Lᵀ
	dirty bool      // theta and chol are stale
	count int
	tmp   []float64
}

// NewRidge returns a regression on d features with regularization lambda > 0.
func NewRidge(d int, lambda float64) (*Ridge, error) {
	if d < 1 {
		return nil, fmt.Errorf("linalg: a ridge model needs at least one feature, got %d", d)
	}
	if !(lambda > 0) || math.IsInf(lambda, 0) {
		return nil, fmt.Errorf("linalg: lambda must be positive and finite, got %v", lambda)
	}
	r := &Ridge{
		d:     d,
		inv:   make([]float64, d*d),
		b:     make([]float64, d),
		theta: make([]float64, d),
		tmp:   make([]float64, d),
		dirty: true,
	}
	for i := range d {
		r.inv[i*d+i] = 1 / lambda
	}
	return r, nil
}

// Dim returns the number of features.
func (r *Ridge) Dim() int { return r.d }

// Count returns the number of records learned.
func (r *Ridge) Count() int { return r.count }

// Update learns from one record: features x and target y.
func (r *Ridge) Update(x []float64, y float64) error {
	if err := r.check(x); err != nil {
		return err
	}
	if math.IsNaN(y) || math.IsInf(y, 0) {
		return fmt.Errorf("linalg: target %v is not finite", y)
	}
	d := r.d
	// v = A⁻¹x, then A⁻¹ ← A⁻¹ - v vᵀ / (1 + xᵀv).
	r.mulInv(x, r.tmp)
	v := r.tmp
	denom := 1 + dot(x, v)
	for i := range d {
		for j := range d {
			r.inv[i*d+j] -= v[i] * v[j] / denom
		}
	}
	for i := range d {
		r.b[i] += y * x[i]
	}
	r.count++
	r.dirty = true
	return nil
}

// Predict returns θᵀx, the prediction for features x.
func (r *Ridge) Predict(x []float64) (float64, error) {
	if err := r.check(x); err != nil {
		return 0, err
	}
	r.refresh()
	return dot(r.theta, x), nil
}

// Variance returns xᵀA⁻¹x, the uncertainty of the prediction for x. It is
// large for features the model has rarely seen.
func (r *Ridge) Variance(x []float64) (float64, error) {
	if err := r.check(x); err != nil {
		return 0, err
	}
	r.mulInv(x, r.tmp)
	return dot(x, r.tmp), nil
}

// Theta returns a copy of the coefficients θ = A⁻¹b.
func (r *Ridge) Theta() []float64 {
	r.refresh()
	return append([]float64(nil), r.theta...)
}

// Sample draws θ + scale·z with z ~ N(0, A⁻¹) from the standard normal draws
// std, which must have d elements. Adding this to the coefficients of a
// Thompson sampler gives a draw from the posterior.
func (r *Ridge) Sample(std []float64, scale float64) ([]float64, error) {
	out := make([]float64, r.d)
	if err := r.SampleInto(out, std, scale); err != nil {
		return nil, err
	}
	return out, nil
}

// SampleInto is Sample without allocation: it writes the draw into dst, which
// must have d elements.
func (r *Ridge) SampleInto(dst, std []float64, scale float64) error {
	if len(std) != r.d || len(dst) != r.d {
		return fmt.Errorf("linalg: %d standard normal draws and %d outputs for %d features", len(std), len(dst), r.d)
	}
	if err := r.factor(); err != nil {
		return err
	}
	r.refresh()
	for i := range r.d {
		s := 0.0
		for j := 0; j <= i; j++ {
			s += r.chol[i*r.d+j] * std[j]
		}
		dst[i] = r.theta[i] + scale*s
	}
	return nil
}

// Inverse returns a copy of A⁻¹ row by row. It is meant for tests and
// diagnostics.
func (r *Ridge) Inverse() []float64 {
	return append([]float64(nil), r.inv...)
}

func (r *Ridge) check(x []float64) error {
	if len(x) != r.d {
		return fmt.Errorf("linalg: %d features for a model with %d", len(x), r.d)
	}
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("linalg: feature %d is not finite: %v", i, v)
		}
	}
	return nil
}

func (r *Ridge) mulInv(x, out []float64) {
	d := r.d
	for i := range d {
		s := 0.0
		for j := range d {
			s += r.inv[i*d+j] * x[j]
		}
		out[i] = s
	}
}

func (r *Ridge) refresh() {
	if !r.dirty {
		return
	}
	d := r.d
	for i := range d {
		s := 0.0
		for j := range d {
			s += r.inv[i*d+j] * r.b[j]
		}
		r.theta[i] = s
	}
	r.dirty = false
	r.chol = nil
}

// factor computes the Cholesky factor of A⁻¹, which is symmetric positive
// definite. It is cached until the next update.
func (r *Ridge) factor() error {
	r.refresh()
	if r.chol != nil {
		return nil
	}
	l, err := cholesky(r.inv, r.d)
	if err != nil {
		return err
	}
	r.chol = l
	return nil
}

// cholesky returns the lower triangular L with a = L Lᵀ for the symmetric
// positive definite n×n matrix a (row-major).
func cholesky(a []float64, n int) ([]float64, error) {
	l := make([]float64, n*n)
	for i := range n {
		for j := 0; j <= i; j++ {
			s := a[i*n+j]
			for k := range j {
				s -= l[i*n+k] * l[j*n+k]
			}
			if i == j {
				if s <= 0 || math.IsNaN(s) {
					return nil, errors.New("linalg: matrix is not positive definite")
				}
				l[i*n+i] = math.Sqrt(s)
			} else {
				l[i*n+j] = s / l[j*n+j]
			}
		}
	}
	return l, nil
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
