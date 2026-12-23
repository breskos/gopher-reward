package recurrent

import (
	"math"
	"math/rand/v2"
	"testing"
)

// cellLoss returns the squared-error loss of an episode for any cell.
func cellLoss(c cell, xs, targets [][]float64) float64 {
	tr, err := c.forward(xs)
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

// checkGradient compares the BPTT gradient of c with numerical differences.
func checkGradient(t *testing.T, c cell, xs, targets [][]float64) {
	t.Helper()
	tr, err := c.forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	dOut := make([][]float64, len(xs))
	for k := range xs {
		dOut[k] = make([]float64, len(targets[k]))
		for o := range targets[k] {
			dOut[k][o] = tr.Output[k][o] - targets[k][o]
		}
	}
	grads := c.newGrads()
	if err := tr.Backward(dOut, grads); err != nil {
		t.Fatal(err)
	}
	const h = 1e-6
	gt := grads.tensors()
	for ti, p := range c.tensors() {
		for i := range *p {
			orig := (*p)[i]
			(*p)[i] = orig + h
			up := cellLoss(c, xs, targets)
			(*p)[i] = orig - h
			down := cellLoss(c, xs, targets)
			(*p)[i] = orig
			want := (up - down) / (2 * h)
			got := (*gt[ti])[i]
			if math.Abs(got-want) > 1e-6*math.Max(1, math.Abs(want)) {
				t.Fatalf("tensor %d element %d: BPTT %v, numeric %v", ti, i, got, want)
			}
		}
	}
}

func episode(rng *rand.Rand, T, in, out int) ([][]float64, [][]float64) {
	xs := make([][]float64, T)
	targets := make([][]float64, T)
	for k := range T {
		xs[k] = make([]float64, in)
		for j := range in {
			xs[k][j] = rng.NormFloat64()
		}
		targets[k] = make([]float64, out)
		for j := range out {
			targets[k][j] = rng.NormFloat64()
		}
	}
	return xs, targets
}

func TestLSTMBPTTMatchesNumericalGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	l, err := NewLSTM(2, 3, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	xs, targets := episode(rng, 5, 2, 2)
	checkGradient(t, l, xs, targets)
}

func TestLSTMStepMatchesForward(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 10))
	l, _ := NewLSTM(3, 4, 2, rng)
	xs, _ := episode(rng, 4, 3, 2)
	tr, err := l.Forward(xs)
	if err != nil {
		t.Fatal(err)
	}
	s := l.NewState()
	for k, x := range xs {
		y, next, err := l.Step(s, x)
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

func TestLSTMChecksShapes(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	if _, err := NewLSTM(0, 2, 1, rng); err == nil {
		t.Fatal("zero input accepted")
	}
	l, _ := NewLSTM(2, 2, 1, rng)
	if _, err := l.Forward([][]float64{{1, 2, 3}}); err == nil {
		t.Fatal("wrong observation size accepted")
	}
	if _, _, err := l.Step(make(State, 3), []float64{1, 2}); err == nil {
		t.Fatal("wrong state size accepted")
	}
	tr, _ := l.Forward([][]float64{{1, 2}})
	if err := tr.Backward(nil, l.zeros()); err == nil {
		t.Fatal("missing output gradients accepted")
	}
	if err := tr.Backward([][]float64{{0}}, &GRU{}); err == nil {
		t.Fatal("gradients of the wrong cell accepted")
	}
}

func TestGRUBPTTThroughInterface(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	g, _ := NewGRU(2, 3, 2, rng)
	xs, targets := episode(rng, 4, 2, 2)
	checkGradient(t, g, xs, targets)
}
