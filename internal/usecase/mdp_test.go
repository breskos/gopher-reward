package usecase

import (
	"math"
	"math/rand/v2"
	"testing"
)

// A two-state toy with a known answer: in state 0 action 0 pays 1 and stays,
// action 1 pays 0 and moves to state 1, which pays 2 and stays.
func TestSolveToyMDP(t *testing.T) {
	model := func(s, a int) (float64, []Outcome) {
		switch {
		case s == 0 && a == 0:
			return 1, []Outcome{{Next: 0, Prob: 1}}
		case s == 0:
			return 0, []Outcome{{Next: 1, Prob: 1}}
		default:
			return 2, []Outcome{{Next: 1, Prob: 1}}
		}
	}
	const g = 0.9
	v, pol, err := Solve(2, 2, model, g)
	if err != nil {
		t.Fatal(err)
	}
	// V(1) = 2/(1-g); V(0) = max(1/(1-g), 0 + g*V(1)).
	want1 := 2 / (1 - g)
	want0 := math.Max(1/(1-g), g*want1)
	if math.Abs(v[1]-want1) > 1e-6 || math.Abs(v[0]-want0) > 1e-6 {
		t.Fatalf("values %v, want [%v %v]", v, want0, want1)
	}
	// Staying at 0 is worth 10; moving to 1 and staying there is worth 0.9*20 = 18.
	if pol[0] != 1 || pol[1] != 0 {
		t.Fatalf("policy %v; moving from 0 to 1 is better here", pol)
	}
	ev, err := EvaluatePolicy(2, model, g, pol)
	if err != nil {
		t.Fatal(err)
	}
	for s := range v {
		if math.Abs(ev[s]-v[s]) > 1e-6 {
			t.Fatalf("policy evaluation %v differs from the optimal values %v", ev, v)
		}
	}
}

func TestMDPValidation(t *testing.T) {
	m := func(s, a int) (float64, []Outcome) { return 0, []Outcome{{Next: 0, Prob: 1}} }
	if _, _, err := Solve(0, 1, m, 0.9); err == nil {
		t.Error("no states accepted")
	}
	if _, _, err := Solve(1, 1, m, 1); err == nil {
		t.Error("discount 1 accepted")
	}
	if _, err := EvaluatePolicy(2, m, 0.9, []int{0}); err == nil {
		t.Error("short policy accepted")
	}
}

// The optimal inventory policy is never worse than any base-stock policy, in
// any stock level, and evaluating it reproduces its values.
func TestInventoryOptimalDominates(t *testing.T) {
	in := DefaultInventory()
	v, pol, err := in.Solve()
	if err != nil {
		t.Fatal(err)
	}
	ev, err := EvaluatePolicy(in.Max+1, in.Model(), in.Gamma, pol)
	if err != nil {
		t.Fatal(err)
	}
	for s := range v {
		if math.Abs(ev[s]-v[s]) > 1e-6 {
			t.Fatalf("state %d: evaluation %v, optimal %v", s, ev[s], v[s])
		}
	}
	for level := 0; level <= in.Max; level++ {
		bv, err := EvaluatePolicy(in.Max+1, in.Model(), in.Gamma, in.BaseStock(level))
		if err != nil {
			t.Fatal(err)
		}
		for s := range v {
			if bv[s] > v[s]+1e-6 {
				t.Fatalf("base-stock %d beats the optimum in state %d: %v > %v", level, s, bv[s], v[s])
			}
		}
	}
}

// The environment's reward and next stock, averaged over many draws, match the
// exact model in one step from a given state.
func TestInventoryStepMatchesModel(t *testing.T) {
	in := DefaultInventory()
	model := in.Model()
	for _, c := range []struct{ s, a int }{{0, 0}, {5, 3}, {20, 10}, {12, 0}} {
		exact, outs := model(c.s, c.a)
		exactNext := 0.0
		for _, o := range outs {
			exactNext += o.Prob * float64(o.Next)
		}
		e, err := NewInventoryEnv(in)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, 2))
		const n = 200_000
		sumR, sumNext := 0.0, 0.0
		for range n {
			e.stock = c.s
			e.rng = rng
			st, err := e.Step([]float64{float64(c.a)})
			if err != nil {
				t.Fatal(err)
			}
			sumR += st.Reward
			sumNext += st.Observation[0] * float64(in.Max)
		}
		if got := sumR / n; math.Abs(got-exact) > 0.05 {
			t.Errorf("state %d action %d: reward %v, exact %v", c.s, c.a, got, exact)
		}
		if got := sumNext / n; math.Abs(got-exactNext) > 0.05 {
			t.Errorf("state %d action %d: next stock %v, exact %v", c.s, c.a, got, exactNext)
		}
	}
}

func TestInventoryEnvErrors(t *testing.T) {
	e, _ := NewInventoryEnv(DefaultInventory())
	if _, err := e.Step([]float64{0}); err == nil {
		t.Error("step before reset accepted")
	}
	if _, err := e.Reset(nil); err == nil {
		t.Error("nil random source accepted")
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	for _, a := range [][]float64{{11}, {-1}, {1.5}, {0, 0}} {
		if _, err := e.Step(a); err == nil {
			t.Errorf("action %v accepted", a)
		}
	}
	if _, err := NewInventoryEnv(Inventory{}); err == nil {
		t.Error("zero inventory accepted")
	}
}

// The maintenance environment's average reward matches the exact model in one step.
func TestMaintenanceStepMatchesModel(t *testing.T) {
	m := DefaultMaintenance()
	model := m.Model()
	for _, c := range []struct{ w, a int }{{0, 0}, {3, 0}, {10, 0}, {0, 1}, {7, 1}} {
		exact, outs := model(c.w, c.a)
		exactNext := 0.0
		for _, o := range outs {
			exactNext += o.Prob * float64(o.Next)
		}
		e, err := NewMaintenanceEnv(m)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(3, 4))
		const n = 200_000
		sumR, sumNext := 0.0, 0.0
		for range n {
			e.wear = c.w
			e.rng = rng
			st, err := e.Step([]float64{float64(c.a)})
			if err != nil {
				t.Fatal(err)
			}
			sumR += st.Reward
			sumNext += st.Observation[0] * float64(m.Max)
		}
		if got := sumR / n; math.Abs(got-exact) > 0.05 {
			t.Errorf("wear %d action %d: reward %v, exact %v", c.w, c.a, got, exact)
		}
		if got := sumNext / n; math.Abs(got-exactNext) > 0.05 {
			t.Errorf("wear %d action %d: next wear %v, exact %v", c.w, c.a, got, exactNext)
		}
	}
}

// The optimal maintenance policy is at least as good as every threshold policy in every state.
func TestMaintenanceOptimalDominatesThresholds(t *testing.T) {
	m := DefaultMaintenance()
	v, pol, err := m.Solve()
	if err != nil {
		t.Fatal(err)
	}
	for k := 0; k <= m.Max+1; k++ {
		tv, err := EvaluatePolicy(m.Max+1, m.Model(), m.Gamma, m.Threshold(k))
		if err != nil {
			t.Fatal(err)
		}
		for s := range v {
			if tv[s] > v[s]+1e-6 {
				t.Fatalf("threshold %d beats the optimum in wear %d: %v > %v", k, s, tv[s], v[s])
			}
		}
	}
	if pol[0] != 0 {
		t.Errorf("a new machine is serviced in the optimal policy: %v", pol)
	}
}

func TestMaintenanceEnvErrors(t *testing.T) {
	e, _ := NewMaintenanceEnv(DefaultMaintenance())
	if _, err := e.Step([]float64{0}); err == nil {
		t.Error("step before reset accepted")
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{2}); err == nil {
		t.Error("action 2 accepted")
	}
	if _, err := NewMaintenanceEnv(Maintenance{}); err == nil {
		t.Error("zero maintenance accepted")
	}
}
