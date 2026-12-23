package recurrent

import (
	"math"
	"math/rand/v2"
	"testing"
)

// lossOf returns the squared-error loss of the episode against the targets.
func lossOf(g *GRU, xs, targets [][]float64) float64 {
	tr, err := g.Forward(xs)
	if err != nil {
		panic(err)
	}
	l := 0.0
	for k := range xs {
		for o := range targets[k] {
			d := tr.Output[k][o] - targets[k][o]
			l += 0.5 * d * d
		}
	}
	return l
}

func TestBPTTMatchesNumericalGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	g, err := NewGRU(2, 3, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	const T = 5
	xs := make([][]float64, T)
	targets := make([][]float64, T)
	for k := range T {
		xs[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
		targets[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
	}
	tr, err := g.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	dOut := make([][]float64, T)
	for k := range T {
		dOut[k] = []float64{tr.Output[k][0] - targets[k][0], tr.Output[k][1] - targets[k][1]}
	}
	grads := g.zeros()
	if err := tr.Backward(dOut, grads); err != nil {
		t.Fatal(err)
	}
	const h = 1e-6
	gt := grads.tensors()
	for ti, p := range g.tensors() {
		for i := range *p {
			orig := (*p)[i]
			(*p)[i] = orig + h
			up := lossOf(g, xs, targets)
			(*p)[i] = orig - h
			down := lossOf(g, xs, targets)
			(*p)[i] = orig
			want := (up - down) / (2 * h)
			got := (*gt[ti])[i]
			if math.Abs(got-want) > 1e-6*math.Max(1, math.Abs(want)) {
				t.Fatalf("tensor %d element %d: BPTT %v, numeric %v", ti, i, got, want)
			}
		}
	}
}

func TestStepMatchesForward(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	g, _ := NewGRU(3, 4, 2, rng)
	xs := [][]float64{{1, 0, -1}, {0.5, 0.2, 0.1}, {-1, 1, 0}}
	tr, err := g.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	s := g.NewState()
	for k, x := range xs {
		y, next, err := g.Step(s, x)
		if err != nil {
			t.Fatal(err)
		}
		for o := range y {
			if math.Abs(y[o]-tr.Output[k][o]) > 1e-12 {
				t.Fatalf("step %d output differs from Forward", k)
			}
		}
		s = next
	}
}

func TestGRUChecksShapes(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	if _, err := NewGRU(0, 2, 1, rng); err == nil {
		t.Fatal("zero input accepted")
	}
	g, _ := NewGRU(2, 2, 1, rng)
	if _, err := g.Forward([][]float64{{1, 2, 3}}); err == nil {
		t.Fatal("wrong observation size accepted")
	}
	if _, _, err := g.Step(make(State, 3), []float64{1, 2}); err == nil {
		t.Fatal("wrong state size accepted")
	}
	tr, _ := g.Forward([][]float64{{1, 2}})
	if err := tr.Backward(nil, g.zeros()); err == nil {
		t.Fatal("missing output gradients accepted")
	}
}
