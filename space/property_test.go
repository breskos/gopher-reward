package space

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestBoxSampleAlwaysContained checks the sampler on many random boxes,
// including very narrow and very wide ones.
func TestBoxSampleAlwaysContained(t *testing.T) {
	rng := rand.New(rand.NewPCG(10, 20))
	for trial := range 200 {
		dim := 1 + rng.IntN(6)
		low, high := make([]float64, dim), make([]float64, dim)
		scale := math.Pow(10, float64(rng.IntN(13)-6))
		for i := range dim {
			a := (rng.Float64()*2 - 1) * scale
			b := (rng.Float64()*2 - 1) * scale
			low[i], high[i] = min(a, b), max(a, b)
		}
		b, err := NewBox(low, high)
		if err != nil {
			t.Fatalf("trial %d: %v", trial, err)
		}
		for range 50 {
			x := b.Sample(rng)
			if !b.Contains(x) {
				t.Fatalf("trial %d: sample %v outside [%v, %v]", trial, x, low, high)
			}
			enc, err := b.Encode(x)
			if err != nil || !equal(enc, x) {
				t.Fatalf("trial %d: Encode(%v) = %v, %v", trial, x, enc, err)
			}
		}
	}
}

// TestBoxDegenerateElement checks a box whose lower and upper bound are equal.
func TestBoxDegenerateElement(t *testing.T) {
	b, err := NewBox([]float64{2, 0}, []float64{2, 1})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	for range 100 {
		if x := b.Sample(rng); x[0] != 2 {
			t.Fatalf("degenerate element sampled as %v", x[0])
		}
	}
	if b.Contains([]float64{2.0000001, 0.5}) {
		t.Fatal("value above the degenerate bound accepted")
	}
}

// TestDiscreteEncodeRoundTrip checks that every value encodes to a one-hot
// vector with exactly the value's index set.
func TestDiscreteEncodeRoundTrip(t *testing.T) {
	for n := 1; n <= 12; n++ {
		d, err := NewDiscrete(n)
		if err != nil {
			t.Fatal(err)
		}
		for k := range n {
			v, err := d.Encode([]float64{float64(k)})
			if err != nil {
				t.Fatal(err)
			}
			if len(v) != n {
				t.Fatalf("n=%d: encoded length %d", n, len(v))
			}
			sum := 0.0
			for i, x := range v {
				sum += x
				if (i == k) != (x == 1) {
					t.Fatalf("n=%d k=%d: encoding %v", n, k, v)
				}
			}
			if sum != 1 {
				t.Fatalf("n=%d k=%d: not one-hot: %v", n, k, v)
			}
		}
	}
}

func TestDiscreteRejectsNonIndices(t *testing.T) {
	d, _ := NewDiscrete(4)
	for _, x := range [][]float64{{-0.0001}, {1.5}, {4}, {math.Inf(1)}, {math.NaN()}, {1, 0}, nil} {
		if d.Contains(x) {
			t.Errorf("Contains(%v) = true", x)
		}
		if _, err := d.Encode(x); err == nil {
			t.Errorf("Encode(%v) returned no error", x)
		}
	}
}

func TestDegenerateBoxRejectsOtherValues(t *testing.T) {
	b, err := NewBox([]float64{0}, []float64{0})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := b.Encode([]float64{1}); err == nil {
		t.Fatal("Encode outside a single-point box returned no error")
	}
}
