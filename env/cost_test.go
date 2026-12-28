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

func TestWithCostsReportsEveryCost(t *testing.T) {
	inner := &seqEnv{obs: [][]float64{{0}, {2}, {5}}}
	if _, err := WithCosts(nil, 2, func(_, _ []float64) []float64 { return nil }); err == nil {
		t.Error("nil environment gave no error")
	}
	if _, err := WithCosts(inner, 0, func(_, _ []float64) []float64 { return nil }); err == nil {
		t.Error("zero costs gave no error")
	}
	if _, err := WithCosts(inner, 2, nil); err == nil {
		t.Error("nil cost function gave no error")
	}
	e, err := WithCosts(inner, 2, func(a, obs []float64) []float64 { return []float64{obs[0], 10 * a[0]} })
	if err != nil {
		t.Fatal(err)
	}
	cr := e.(CostsReporter)
	if cr.Costs() != 2 || cr.LastCosts()[0] != 0 || cr.LastCosts()[1] != 0 {
		t.Fatalf("before any step: %d costs %v", cr.Costs(), cr.LastCosts())
	}
	if _, err := e.Reset(nil); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{0.5}); err != nil {
		t.Fatal(err)
	}
	got := cr.LastCosts()
	if got[0] != 2 || got[1] != 5 || e.(CostReporter).LastCost() != 2 {
		t.Fatalf("costs %v, LastCost %v; want [2 5] and 2", got, e.(CostReporter).LastCost())
	}
	got[0] = 99 // the caller's copy
	if cr.LastCosts()[0] != 2 {
		t.Fatal("LastCosts shares its slice with the caller")
	}
	if _, err := e.Reset(nil); err != nil {
		t.Fatal(err)
	}
	if c := cr.LastCosts(); c[0] != 0 || c[1] != 0 {
		t.Fatalf("costs after a reset %v", c)
	}

	// A single cost reports itself as one of several.
	one, err := WithCost(&seqEnv{obs: [][]float64{{0}, {4}}}, func(obs []float64) float64 { return obs[0] })
	if err != nil {
		t.Fatal(err)
	}
	if _, err := one.Reset(nil); err != nil {
		t.Fatal(err)
	}
	if _, err := one.Step(nil); err != nil {
		t.Fatal(err)
	}
	if c := one.(CostsReporter); c.Costs() != 1 || c.LastCosts()[0] != 4 {
		t.Fatalf("a single cost: %d costs %v", c.Costs(), c.LastCosts())
	}
}

func TestWithCostsRejectsBadCosts(t *testing.T) {
	for name, f := range map[string]func(_, _ []float64) []float64{
		"too few":  func(_, _ []float64) []float64 { return []float64{1} },
		"too many": func(_, _ []float64) []float64 { return []float64{1, 2, 3} },
		"NaN":      func(_, _ []float64) []float64 { return []float64{1, math.NaN()} },
	} {
		e, err := WithCosts(&seqEnv{obs: [][]float64{{0}, {1}}}, 2, f)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e.Reset(nil); err != nil {
			t.Fatal(err)
		}
		if _, err := e.Step(nil); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	fail := &seqEnv{obs: [][]float64{{0}}, stepErr: errors.New("boom")}
	e, _ := WithCosts(fail, 2, func(_, _ []float64) []float64 { return []float64{0, 0} })
	if _, err := e.Step(nil); err == nil {
		t.Error("the inner environment's error was lost")
	}
}

func TestWithCostsSnapshotRoundTrip(t *testing.T) {
	two := func(_, _ []float64) []float64 { return []float64{3, 4} }
	a := newSnapCounter(t, 5)
	ca, err := WithCosts(a, 2, two)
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
	cb, _ := WithCosts(b, 2, two)
	if err := RestoreOf(cb, data); err != nil {
		t.Fatal(err)
	}
	if c := cb.(CostsReporter).LastCosts(); c[0] != 3 || c[1] != 4 || b.n != 5 {
		t.Fatalf("restored costs %v and inner %d", c, b.n)
	}
	three, _ := WithCosts(newSnapCounter(t, 0), 3, func(_, _ []float64) []float64 { return []float64{0, 0, 0} })
	if err := RestoreOf(three, data); err == nil {
		t.Error("a state of two costs was restored into three")
	}
	one, _ := WithCost(newSnapCounter(t, 0), func([]float64) float64 { return 0 })
	if err := RestoreOf(one, data); err == nil {
		t.Error("a state of two costs was restored into a single cost")
	}
}
