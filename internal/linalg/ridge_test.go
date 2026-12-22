package linalg

import (
	"math"
	"math/rand/v2"
	"testing"
)

// invert returns the inverse of the n×n matrix a by Gauss-Jordan elimination,
// as an independent reference for the Sherman-Morrison updates.
func invert(a []float64, n int) []float64 {
	m := make([]float64, n*2*n)
	for i := range n {
		for j := range n {
			m[i*2*n+j] = a[i*n+j]
		}
		m[i*2*n+n+i] = 1
	}
	for col := range n {
		piv := col
		for r := col + 1; r < n; r++ {
			if math.Abs(m[r*2*n+col]) > math.Abs(m[piv*2*n+col]) {
				piv = r
			}
		}
		for j := range 2 * n {
			m[col*2*n+j], m[piv*2*n+j] = m[piv*2*n+j], m[col*2*n+j]
		}
		p := m[col*2*n+col]
		for j := range 2 * n {
			m[col*2*n+j] /= p
		}
		for r := range n {
			if r == col {
				continue
			}
			f := m[r*2*n+col]
			for j := range 2 * n {
				m[r*2*n+j] -= f * m[col*2*n+j]
			}
		}
	}
	out := make([]float64, n*n)
	for i := range n {
		copy(out[i*n:(i+1)*n], m[i*2*n+n:i*2*n+2*n])
	}
	return out
}

func TestNewRidgeValidation(t *testing.T) {
	if _, err := NewRidge(0, 1); err == nil {
		t.Error("zero features accepted")
	}
	for _, l := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		if _, err := NewRidge(2, l); err == nil {
			t.Errorf("lambda %v accepted", l)
		}
	}
	r, err := NewRidge(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if r.Dim() != 3 || r.Count() != 0 {
		t.Fatalf("Dim, Count = %d, %d", r.Dim(), r.Count())
	}
}

// TestSequentialUpdatesMatchBatchInverse checks the Sherman-Morrison updates
// against the direct inverse of λI + Σxxᵀ after many records.
func TestSequentialUpdatesMatchBatchInverse(t *testing.T) {
	const d, lambda = 4, 0.5
	r, _ := NewRidge(d, lambda)
	rng := rand.New(rand.NewPCG(1, 2))
	a := make([]float64, d*d)
	for i := range d {
		a[i*d+i] = lambda
	}
	for range 500 {
		x := make([]float64, d)
		for i := range x {
			x[i] = rng.NormFloat64()
		}
		if err := r.Update(x, rng.NormFloat64()); err != nil {
			t.Fatal(err)
		}
		for i := range d {
			for j := range d {
				a[i*d+j] += x[i] * x[j]
			}
		}
	}
	want := invert(a, d)
	got := r.Inverse()
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-8 {
			t.Fatalf("inverse entry %d = %v, want %v", i, got[i], want[i])
		}
	}
	if r.Count() != 500 {
		t.Fatalf("Count = %d", r.Count())
	}
}

// TestRecoversLinearModel checks that ridge regression finds the coefficients of
// a noise-free linear function with a small regularization.
func TestRecoversLinearModel(t *testing.T) {
	truth := []float64{2, -1, 0.5}
	r, _ := NewRidge(3, 1e-6)
	rng := rand.New(rand.NewPCG(3, 4))
	for range 300 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		y := 0.0
		for i := range x {
			y += truth[i] * x[i]
		}
		_ = r.Update(x, y)
	}
	theta := r.Theta()
	for i := range truth {
		if math.Abs(theta[i]-truth[i]) > 1e-4 {
			t.Fatalf("theta = %v, want %v", theta, truth)
		}
	}
	p, err := r.Predict([]float64{1, 1, 1})
	if err != nil || math.Abs(p-1.5) > 1e-4 {
		t.Fatalf("Predict = %v, %v; want 1.5", p, err)
	}
}

// TestVarianceShrinksWithData checks that uncertainty falls for features that
// are seen often.
func TestVarianceShrinksWithData(t *testing.T) {
	r, _ := NewRidge(2, 1)
	x := []float64{1, 0}
	v0, _ := r.Variance(x)
	for range 100 {
		_ = r.Update(x, 0)
	}
	v1, _ := r.Variance(x)
	unseen, _ := r.Variance([]float64{0, 1})
	if !(v1 < v0/10) {
		t.Fatalf("variance did not shrink: %v -> %v", v0, v1)
	}
	if unseen <= v1 {
		t.Fatalf("unseen direction should stay uncertain: %v vs %v", unseen, v1)
	}
}

func TestRidgeRejectsBadInput(t *testing.T) {
	r, _ := NewRidge(2, 1)
	if err := r.Update([]float64{1}, 0); err == nil {
		t.Error("wrong length accepted")
	}
	if err := r.Update([]float64{math.NaN(), 0}, 0); err == nil {
		t.Error("NaN feature accepted")
	}
	if err := r.Update([]float64{1, 0}, math.Inf(1)); err == nil {
		t.Error("infinite target accepted")
	}
	if _, err := r.Predict([]float64{1, 2, 3}); err == nil {
		t.Error("Predict with wrong length accepted")
	}
	if _, err := r.Variance([]float64{math.Inf(-1), 0}); err == nil {
		t.Error("Variance of infinite feature accepted")
	}
	if r.Count() != 0 {
		t.Fatal("rejected records were counted")
	}
}

// TestSampleHasPosteriorCovariance draws from the posterior and compares the
// sample covariance with A⁻¹.
func TestSampleHasPosteriorCovariance(t *testing.T) {
	r, _ := NewRidge(2, 1)
	rng := rand.New(rand.NewPCG(5, 6))
	for range 50 {
		_ = r.Update([]float64{rng.NormFloat64(), rng.NormFloat64()}, rng.NormFloat64())
	}
	inv := r.Inverse()
	const n = 40000
	var m [2]float64
	var cov [2][2]float64
	draws := make([][2]float64, n)
	for i := range n {
		s, err := r.Sample([]float64{rng.NormFloat64(), rng.NormFloat64()}, 1)
		if err != nil {
			t.Fatal(err)
		}
		draws[i] = [2]float64{s[0], s[1]}
		m[0] += s[0] / n
		m[1] += s[1] / n
	}
	theta := r.Theta()
	for _, d := range draws {
		for i := range 2 {
			for j := range 2 {
				cov[i][j] += (d[i] - m[i]) * (d[j] - m[j]) / n
			}
		}
	}
	for i := range 2 {
		if math.Abs(m[i]-theta[i]) > 0.01 {
			t.Fatalf("sample mean %v, theta %v", m, theta)
		}
		for j := range 2 {
			if math.Abs(cov[i][j]-inv[i*2+j]) > 0.01 {
				t.Fatalf("sample covariance %v, A⁻¹ %v", cov, inv)
			}
		}
	}
}

func TestSampleRejectsWrongLength(t *testing.T) {
	r, _ := NewRidge(2, 1)
	if _, err := r.Sample([]float64{0}, 1); err == nil {
		t.Fatal("wrong number of draws accepted")
	}
}

func TestCholeskyRejectsIndefinite(t *testing.T) {
	if _, err := cholesky([]float64{1, 2, 2, 1}, 2); err == nil {
		t.Fatal("indefinite matrix factored")
	}
	l, err := cholesky([]float64{4, 2, 2, 3}, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{2, 0, 1, math.Sqrt(2)}
	for i := range want {
		if math.Abs(l[i]-want[i]) > 1e-12 {
			t.Fatalf("L = %v, want %v", l, want)
		}
	}
}
