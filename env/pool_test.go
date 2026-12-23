package env

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/space"
)

// tally is a deterministic environment: it counts its steps and terminates
// after limit of them.
type tally struct {
	n, limit int
	ready    bool
	fail     bool
}

func (c *tally) ObservationSpace() space.Space { return nil }
func (c *tally) ActionSpace() space.Space      { return nil }

func (c *tally) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, ErrNilRand
	}
	c.n = int(rng.Uint64() % 5)
	c.ready = true
	return []float64{float64(c.n)}, nil
}

func (c *tally) Step(action []float64) (Step, error) {
	if !c.ready {
		return Step{}, ErrNotReset
	}
	if c.fail {
		return Step{}, ErrInvalidAction
	}
	c.n += int(action[0])
	return Step{Observation: []float64{float64(c.n)}, Reward: action[0], Terminated: c.n >= c.limit}, nil
}

func TestPoolNeedsEnvironments(t *testing.T) {
	if _, err := NewPool(); err == nil {
		t.Fatal("empty pool accepted")
	}
	if _, err := NewPool(nil); err == nil {
		t.Fatal("nil environment accepted")
	}
}

func TestPoolStepsEachEnvironmentLikeItsOwn(t *testing.T) {
	a, b := &tally{limit: 100}, &tally{limit: 100}
	p, err := NewPool(a, b)
	if err != nil {
		t.Fatal(err)
	}
	rngs := []*rand.Rand{rand.New(rand.NewPCG(1, 1)), rand.New(rand.NewPCG(2, 2))}
	obs, err := p.Reset(rngs)
	if err != nil {
		t.Fatal(err)
	}
	// The pool gives each environment its own random source: a single
	// environment reset with the same source gives the same observation.
	solo := &tally{limit: 100}
	first, _ := solo.Reset(rand.New(rand.NewPCG(1, 1)))
	if obs[0][0] != first[0] {
		t.Fatalf("pool observation %v, solo %v", obs[0], first)
	}
	steps, err := p.Step([][]float64{{1}, {2}})
	if err != nil {
		t.Fatal(err)
	}
	if steps[0].Reward != 1 || steps[1].Reward != 2 {
		t.Fatalf("rewards %v, %v", steps[0].Reward, steps[1].Reward)
	}
}

func TestPoolReportsTheFailingEnvironment(t *testing.T) {
	a, b := &tally{limit: 100}, &tally{limit: 100, fail: true}
	p, _ := NewPool(a, b)
	rngs := []*rand.Rand{rand.New(rand.NewPCG(1, 1)), rand.New(rand.NewPCG(2, 2))}
	if _, err := p.Reset(rngs); err != nil {
		t.Fatal(err)
	}
	steps, err := p.Step([][]float64{{1}, {1}})
	if !errors.Is(err, ErrInvalidAction) {
		t.Fatalf("error %v, want ErrInvalidAction", err)
	}
	if steps[0].Reward != 1 {
		t.Fatal("the other environment's step was not taken")
	}
}

func TestPoolChecksItsArguments(t *testing.T) {
	p, _ := NewPool(&tally{limit: 1})
	if _, err := p.Reset(nil); err == nil {
		t.Fatal("missing random sources accepted")
	}
	if _, err := p.Reset([]*rand.Rand{nil}); !errors.Is(err, ErrNilRand) {
		t.Fatalf("nil random source: %v", err)
	}
	if _, err := p.Step(nil); err == nil {
		t.Fatal("missing actions accepted")
	}
}
