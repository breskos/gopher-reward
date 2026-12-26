package env

import (
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestWithCostArgumentErrors(t *testing.T) {
	inner := &seqEnv{obs: [][]float64{{0}}}
	if _, err := WithCost(nil, func([]float64) float64 { return 0 }); err == nil {
		t.Error("nil environment gave no error")
	}
	if _, err := WithCost(inner, nil); err == nil {
		t.Error("nil cost function gave no error")
	}
}

func TestWithCostReportsTheCostOfEachStep(t *testing.T) {
	inner := &seqEnv{obs: [][]float64{{0}, {2}, {5}}}
	e, err := WithCost(inner, func(obs []float64) float64 { return obs[0] })
	if err != nil {
		t.Fatal(err)
	}
	cr := e.(CostReporter)
	if cr.LastCost() != 0 {
		t.Fatal("a new environment reports a cost before any step")
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(1, 2))); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
	if cr.LastCost() != 2 {
		t.Fatalf("cost %v after a step to observation 2, want 2", cr.LastCost())
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(1, 2))); err != nil {
		t.Fatal(err)
	}
	if cr.LastCost() != 0 {
		t.Fatalf("cost %v after a reset, want 0", cr.LastCost())
	}
	if e.ObservationSpace() != inner.ObservationSpace() || e.ActionSpace() == nil {
		t.Fatal("the spaces are not those of the environment")
	}
}

func TestWithCostPropagatesErrorsAndRejectsNonFinite(t *testing.T) {
	stop := errors.New("broken")
	failing, err := WithCost(&seqEnv{obs: [][]float64{{0}}, stepErr: stop}, func([]float64) float64 { return 0 })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := failing.Step(nil); !errors.Is(err, stop) {
		t.Fatalf("got %v, want the error of the inner step", err)
	}
	for _, v := range []float64{math.NaN(), math.Inf(1)} {
		e, err := WithCost(&seqEnv{obs: [][]float64{{0}}}, func([]float64) float64 { return v })
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e.Step(nil); err == nil || !strings.Contains(err.Error(), "not finite") {
			t.Errorf("cost %v: got %v", v, err)
		}
	}
}

func TestWithCostSnapshotRoundTrip(t *testing.T) {
	a := newSnapCounter(t, 5)
	ca, err := WithCost(a, func([]float64) float64 { return 3 })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := ca.Step(nil); err != nil {
		t.Fatal(err)
	}
	data, err := SnapshotOf(ca)
	if err != nil {
		t.Fatal(err)
	}

	b := newSnapCounter(t, 0)
	cb, err := WithCost(b, func([]float64) float64 { return 3 })
	if err != nil {
		t.Fatal(err)
	}
	if err := RestoreOf(cb, data); err != nil {
		t.Fatal(err)
	}
	if cb.(CostReporter).LastCost() != 3 || b.n != 5 {
		t.Fatalf("restored cost %v and inner %d, want 3 and 5", cb.(CostReporter).LastCost(), b.n)
	}
}

func TestWithCostSnapshotErrors(t *testing.T) {
	plain, err := WithCost(&seqEnv{obs: [][]float64{{0}}}, func([]float64) float64 { return 0 })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SnapshotOf(plain); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("snapshot over an environment without one: %v", err)
	}
	c := plain.(*costEnv)
	if err := c.Restore([]byte("[")); err == nil {
		t.Error("malformed state restored")
	}
	data, err := json.Marshal(costState{Last: 1, Inner: []byte("0")})
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Restore(data); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("restore over an environment without one: %v", err)
	}
}

func TestWithActionCostSeesTheAction(t *testing.T) {
	inner := &seqEnv{obs: [][]float64{{0}, {2}, {5}}}
	if _, err := WithActionCost(nil, func(a, o []float64) float64 { return 0 }); err == nil {
		t.Error("nil environment gave no error")
	}
	if _, err := WithActionCost(inner, nil); err == nil {
		t.Error("nil cost function gave no error")
	}
	e, err := WithActionCost(inner, func(a, o []float64) float64 { return math.Abs(a[0]) + o[0] })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(1, 2))); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{-3}); err != nil {
		t.Fatal(err)
	}
	if got := e.(CostReporter).LastCost(); got != 5 {
		t.Fatalf("cost %v for action -3 reaching observation 2, want 5", got)
	}
}
