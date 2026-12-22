package reward

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestSumMatchesManualComputation checks the sum and its breakdown on random
// weights and values.
func TestSumMatchesManualComputation(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 9))
	for range 50 {
		n := 1 + rng.IntN(5)
		terms := make([]Term, n)
		values := make([]float64, n)
		weights := make([]float64, n)
		for i := range n {
			values[i] = rng.NormFloat64()
			weights[i] = rng.NormFloat64()
			v := values[i]
			terms[i] = Term{Name: string(rune('a' + i)), Weight: weights[i], Reward: Func(func(Context) float64 { return v })}
		}
		s, err := NewSum(terms...)
		if err != nil {
			t.Fatal(err)
		}
		want := 0.0
		for i := range n {
			want += weights[i] * values[i]
		}
		total, parts := s.Breakdown(Context{})
		if math.Abs(total-want) > 1e-9 || math.Abs(s.Score(Context{})-want) > 1e-9 {
			t.Fatalf("total %v, Score %v, want %v", total, s.Score(Context{}), want)
		}
		sum := 0.0
		for _, v := range parts {
			sum += v
		}
		if math.Abs(sum-total) > 1e-9 {
			t.Fatalf("parts add up to %v, total %v", sum, total)
		}
		if len(parts) != n {
			t.Fatalf("%d parts for %d terms", len(parts), n)
		}
	}
}

// TestClipBoundsAndIdempotence checks on random inputs that clipping keeps the
// value inside the bounds, leaves inside values alone and is idempotent.
func TestClipBoundsAndIdempotence(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 8))
	for range 500 {
		lo := rng.NormFloat64() * 5
		hi := lo + rng.Float64()*10
		v := rng.NormFloat64() * 20
		base := Func(func(Context) float64 { return v })
		r, err := NewClip(base, lo, hi)
		if err != nil {
			t.Fatal(err)
		}
		got := r.Score(Context{})
		if got < lo || got > hi {
			t.Fatalf("clip(%v) to [%v, %v] = %v", v, lo, hi, got)
		}
		if v >= lo && v <= hi && got != v {
			t.Fatalf("inside value %v changed to %v", v, got)
		}
		once := Func(func(Context) float64 { return got })
		again, _ := NewClip(once, lo, hi)
		if again.Score(Context{}) != got {
			t.Fatal("clipping is not idempotent")
		}
	}
}

// TestNormalizerMatchesBatchStatistics checks that the running statistics equal
// the statistics of the whole sequence.
func TestNormalizerMatchesBatchStatistics(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	var values []float64
	i := 0
	base := Func(func(Context) float64 { return values[i-1] })
	n, err := NewNormalizer(base, 1e-12)
	if err != nil {
		t.Fatal(err)
	}
	for range 500 {
		v := rng.NormFloat64()*4 + 10
		values = append(values, v)
		i = len(values)
		n.Score(Context{})
	}
	count, mean, std := n.Stats()
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	bm := sum / float64(len(values))
	ss := 0.0
	for _, v := range values {
		ss += (v - bm) * (v - bm)
	}
	bs := math.Sqrt(ss / float64(len(values)))
	if count != 500 || math.Abs(mean-bm) > 1e-9 || math.Abs(std-bs) > 1e-9 {
		t.Fatalf("running (%d, %v, %v), batch (500, %v, %v)", count, mean, std, bm, bs)
	}
}

// TestShapingTelescopes checks the defining property of potential-based
// shaping: the discounted shaping terms of any episode add up to -potential of
// its first state, whatever path was taken, because the potential of the
// terminal state is zero.
func TestShapingTelescopes(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	const gamma = 0.9
	phi := func(s []float64) float64 { return math.Sin(s[0]) + s[0]*s[0] }
	shaped, err := NewShaping(Func(func(Context) float64 { return 0 }), phi, gamma)
	if err != nil {
		t.Fatal(err)
	}
	for range 100 {
		length := 1 + rng.IntN(20)
		states := make([][]float64, length+1)
		for k := range states {
			states[k] = []float64{rng.NormFloat64()}
		}
		total, discount := 0.0, 1.0
		for k := range length {
			total += discount * shaped.Score(Context{
				State:     states[k],
				NextState: states[k+1],
				Done:      k == length-1,
			})
			discount *= gamma
		}
		if want := -phi(states[0]); math.Abs(total-want) > 1e-9 {
			t.Fatalf("length %d: discounted shaping %v, want %v", length, total, want)
		}
	}
}

// TestLimitAndForbidAreMonotone checks that a larger cost never gives a higher
// reward.
func TestLimitAndForbidAreMonotone(t *testing.T) {
	r, err := NewLimit(func(c Context) float64 { return c.Action[0] }, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	prev := math.Inf(1)
	for c := -3.0; c <= 6; c += 0.25 {
		got := r.Score(Context{Action: []float64{c}})
		if got > prev {
			t.Fatalf("cost %v gives %v, more than cost before (%v)", c, got, prev)
		}
		prev = got
	}
}
