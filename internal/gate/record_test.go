package gate

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// countdown ends after three steps with reward 1 and cost 2 per step.
type countdown struct {
	left    int
	stepErr bool
}

func (c *countdown) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{0}, []float64{3})
	return b
}
func (c *countdown) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(2)
	return d
}
func (c *countdown) Reset(*rand.Rand) ([]float64, error) {
	c.left = 3
	return []float64{3}, nil
}
func (c *countdown) Step([]float64) (env.Step, error) {
	if c.stepErr {
		return env.Step{}, errors.New("broken")
	}
	c.left--
	return env.Step{Observation: []float64{float64(c.left)}, Reward: 1, Terminated: c.left == 0}, nil
}
func (c *countdown) LastCost() float64 { return 2 }

// plain hides the cost of countdown.
type plain struct{ e *countdown }

func (p plain) ObservationSpace() space.Space         { return p.e.ObservationSpace() }
func (p plain) ActionSpace() space.Space              { return p.e.ActionSpace() }
func (p plain) Reset(r *rand.Rand) ([]float64, error) { return p.e.Reset(r) }
func (p plain) Step(a []float64) (env.Step, error)    { return p.e.Step(a) }

func TestRecorderRecordsEveryEpisode(t *testing.T) {
	r := Record(&countdown{})
	rng := rand.New(rand.NewPCG(1, 1))
	for ep := range 2 {
		if _, err := r.Reset(rng); err != nil {
			t.Fatal(err)
		}
		for {
			st, err := r.Step([]float64{0})
			if err != nil {
				t.Fatal(err)
			}
			if r.LastCost() != 2 {
				t.Fatalf("episode %d: last cost %v, want 2", ep, r.LastCost())
			}
			if st.Done() {
				break
			}
		}
	}
	// An episode cut short by a reset is not recorded.
	if _, err := r.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
	if _, err := r.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if len(r.Returns) != 2 || r.Returns[1] != 3 || r.Costs[1] != 6 {
		t.Fatalf("returns %v, costs %v, want two episodes of 3 and 6", r.Returns, r.Costs)
	}
}

func TestRecorderWithoutCostAndOnErrors(t *testing.T) {
	c := &countdown{}
	r := Record(plain{c})
	if _, err := r.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	for range 3 {
		if _, err := r.Step(nil); err != nil {
			t.Fatal(err)
		}
	}
	if r.Costs[0] != 0 || r.Returns[0] != 3 || r.LastCost() != 0 {
		t.Fatalf("returns %v, costs %v, want 3 and 0", r.Returns, r.Costs)
	}
	c.stepErr = true
	if _, err := r.Step(nil); err == nil {
		t.Fatal("the error of the environment was not passed on")
	}
}

func TestLastFifth(t *testing.T) {
	for _, c := range []struct {
		v    []float64
		want float64
	}{
		{nil, 0},
		{[]float64{4}, 4},
		{[]float64{1, 2, 3}, 3},
		{[]float64{0, 0, 0, 0, 0, 0, 0, 0, 2, 4}, 3},
	} {
		if got := LastFifth(c.v); got != c.want {
			t.Errorf("LastFifth(%v) = %v, want %v", c.v, got, c.want)
		}
	}
}
