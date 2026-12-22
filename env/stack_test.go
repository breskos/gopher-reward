package env

import (
	"errors"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-reward/space"
)

// ramp emits 1, 2, 3, ... as its observation, one value per step, and
// terminates after limit steps.
type ramp struct {
	n, limit int
	dim      int
	fail     bool
}

func (c *ramp) ObservationSpace() space.Space {
	low := make([]float64, c.dim)
	high := make([]float64, c.dim)
	for i := range high {
		low[i], high[i] = -100, 100
	}
	b, _ := space.NewBox(low, high)
	return b
}
func (c *ramp) ActionSpace() space.Space { return space.Discrete{} }
func (c *ramp) Reset(*rand.Rand) ([]float64, error) {
	c.n = 1
	return c.obs(), nil
}
func (c *ramp) Step([]float64) (Step, error) {
	if c.fail {
		return Step{}, errors.New("boom")
	}
	c.n++
	return Step{Observation: c.obs(), Reward: 1, Terminated: c.n >= c.limit}, nil
}
func (c *ramp) obs() []float64 {
	o := make([]float64, c.dim)
	for i := range o {
		o[i] = float64(c.n)
	}
	return o
}

func TestStackHoldsTheLastObservations(t *testing.T) {
	e, err := Stack(&ramp{limit: 10, dim: 1}, 3)
	if err != nil {
		t.Fatal(err)
	}
	obs, err := e.Reset(nil)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(obs, []float64{1, 1, 1}) {
		t.Fatalf("reset %v, want the first observation repeated", obs)
	}
	want := [][]float64{{1, 1, 2}, {1, 2, 3}, {2, 3, 4}}
	for i, w := range want {
		st, err := e.Step(nil)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(st.Observation, w) {
			t.Fatalf("step %d: %v, want %v", i, st.Observation, w)
		}
	}
}

func TestStackKeepsStepFlags(t *testing.T) {
	e, _ := Stack(&ramp{limit: 3, dim: 1}, 2)
	_, _ = e.Reset(nil)
	st, _ := e.Step(nil)
	if st.Terminated || st.Reward != 1 {
		t.Fatalf("first step %+v", st)
	}
	st, _ = e.Step(nil)
	if !st.Terminated {
		t.Fatalf("third observation should terminate: %+v", st)
	}
}

// With two values per observation, the stack keeps the values apart: the last
// observation comes last, and the bounds repeat for each step.
func TestStackSpaceRepeatsBounds(t *testing.T) {
	inner := &ramp{limit: 5, dim: 2}
	e, err := Stack(inner, 2)
	if err != nil {
		t.Fatal(err)
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok {
		t.Fatalf("observation space %T", e.ObservationSpace())
	}
	if box.Dim() != 4 {
		t.Fatalf("dim %d, want 4", box.Dim())
	}
	obs, _ := e.Reset(nil)
	if len(obs) != 4 || !box.Contains(obs) {
		t.Fatalf("reset %v not in the space", obs)
	}
}

func TestStackRejectsBadInput(t *testing.T) {
	if _, err := Stack(nil, 2); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := Stack(&ramp{dim: 1}, 0); err == nil {
		t.Error("k = 0 accepted")
	}
	disc := &discreteObs{}
	if _, err := Stack(disc, 2); err == nil {
		t.Error("a non-Box observation space accepted")
	}
}

type discreteObs struct{ ramp }

func (d *discreteObs) ObservationSpace() space.Space { return space.Discrete{} }

func TestStackStepBeforeResetAndErrors(t *testing.T) {
	e, _ := Stack(&ramp{limit: 5, dim: 1}, 2)
	if _, err := e.Step(nil); err == nil {
		t.Error("step before reset accepted")
	}
	failing := &ramp{dim: 1, fail: true}
	f, _ := Stack(failing, 2)
	_, _ = f.Reset(nil)
	if _, err := f.Step(nil); err == nil {
		t.Error("inner error not returned")
	}
}
