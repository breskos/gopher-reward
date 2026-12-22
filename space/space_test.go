package space

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"
)

func TestNewDiscreteRejectsEmpty(t *testing.T) {
	if _, err := NewDiscrete(0); err == nil {
		t.Fatal("NewDiscrete(0) returned no error")
	}
}

func TestDiscreteContainsAndEncode(t *testing.T) {
	d, err := NewDiscrete(3)
	if err != nil {
		t.Fatal(err)
	}
	if d.N() != 3 || d.Dim() != 1 || d.Width() != 3 {
		t.Fatalf("N, Dim, Width = %d, %d, %d; want 3, 1, 3", d.N(), d.Dim(), d.Width())
	}
	valid := [][]float64{{0}, {1}, {2}}
	for _, x := range valid {
		if !d.Contains(x) {
			t.Errorf("Contains(%v) = false", x)
		}
	}
	invalid := [][]float64{{3}, {-1}, {0.5}, {math.NaN()}, {}, {0, 0}}
	for _, x := range invalid {
		if d.Contains(x) {
			t.Errorf("Contains(%v) = true", x)
		}
	}

	v, err := d.Encode([]float64{2})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{0, 0, 1}; !equal(v, want) {
		t.Fatalf("Encode(2) = %v, want %v", v, want)
	}
	if _, err := d.Encode([]float64{7}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("Encode(7) error = %v, want ErrNotInSpace", err)
	}
}

func TestDiscreteSampleIsInSpace(t *testing.T) {
	d, _ := NewDiscrete(4)
	rng := rand.New(rand.NewPCG(1, 2))
	seen := map[float64]bool{}
	for range 200 {
		x := d.Sample(rng)
		if !d.Contains(x) {
			t.Fatalf("Sample gave %v, not in the space", x)
		}
		seen[x[0]] = true
	}
	if len(seen) != 4 {
		t.Fatalf("Sample reached %d of 4 values", len(seen))
	}
}

func TestNewBoxValidation(t *testing.T) {
	tests := []struct {
		name      string
		low, high []float64
	}{
		{"empty", nil, nil},
		{"length", []float64{0}, []float64{1, 2}},
		{"nan", []float64{math.NaN()}, []float64{1}},
		{"infinite", []float64{math.Inf(-1)}, []float64{1}},
		{"overflow", []float64{-math.MaxFloat64}, []float64{math.MaxFloat64}},
		{"inverted", []float64{2}, []float64{1}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if _, err := NewBox(tt.low, tt.high); err == nil {
				t.Fatal("NewBox returned no error")
			}
		})
	}
}

func TestBoxContainsSampleEncode(t *testing.T) {
	b, err := NewBox([]float64{-1, 0}, []float64{1, 10})
	if err != nil {
		t.Fatal(err)
	}
	if b.Dim() != 2 || b.Width() != 2 {
		t.Fatalf("Dim, Width = %d, %d; want 2, 2", b.Dim(), b.Width())
	}
	if !b.Contains([]float64{-1, 10}) || !b.Contains([]float64{0, 5}) {
		t.Error("bounds are inclusive, but Contains rejected them")
	}
	for _, x := range [][]float64{{2, 5}, {0, -1}, {math.NaN(), 0}, {0}} {
		if b.Contains(x) {
			t.Errorf("Contains(%v) = true", x)
		}
	}

	rng := rand.New(rand.NewPCG(3, 4))
	for range 500 {
		x := b.Sample(rng)
		if !b.Contains(x) {
			t.Fatalf("Sample gave %v, outside the box", x)
		}
	}

	v, err := b.Encode([]float64{0.5, 3})
	if err != nil {
		t.Fatal(err)
	}
	if !equal(v, []float64{0.5, 3}) {
		t.Fatalf("Encode = %v", v)
	}
	v[0] = 99 // Encode must return a copy
	if b.Contains(v) {
		t.Fatal("Encode did not copy its input")
	}
	if _, err := b.Encode([]float64{5, 5}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("Encode outside the box: error = %v", err)
	}
}

func TestBoxBoundsAreCopies(t *testing.T) {
	low, high := []float64{0}, []float64{1}
	b, err := NewBox(low, high)
	if err != nil {
		t.Fatal(err)
	}
	low[0], high[0] = -5, 5
	if got := b.Low(); got[0] != 0 {
		t.Errorf("NewBox kept the caller's slice: low = %v", got)
	}
	b.Low()[0] = 7
	b.High()[0] = 7
	if !b.Contains([]float64{0.5}) || b.Contains([]float64{7}) {
		t.Error("Low or High returned the internal slices")
	}
}

func TestZeroBoxContainsNothing(t *testing.T) {
	var b Box
	if b.Contains([]float64{0}) || b.Contains(nil) {
		t.Error("zero Box should contain only the empty value")
	}
}

func equal(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
