package usecase

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestPricingTruthsAndBestArms(t *testing.T) {
	p := DefaultPricing()
	if p.BestArm(0) != 2 || p.BestArm(1) != 0 {
		t.Fatalf("best arms %d and %d, want 2 (price 8) and 0 (price 4)", p.BestArm(0), p.BestArm(1))
	}
	// The optimum is the average of the best profit of each segment, by definition.
	want := 0.5*p.Profit(0, 2) + 0.5*p.Profit(1, 0)
	if math.Abs(p.OptimalValue()-want) > 1e-12 {
		t.Fatalf("optimal value %v, want %v", p.OptimalValue(), want)
	}
	// Simulated profit matches the expectation.
	rng := rand.New(rand.NewPCG(1, 1))
	const n = 200_000
	sum := 0.0
	for range n {
		sum += p.Sample(rng, 0, 2)
	}
	if got := sum / n; math.Abs(got-p.Profit(0, 2)) > 0.02 {
		t.Fatalf("simulated profit %v, expected %v", got, p.Profit(0, 2))
	}
}

func TestPricingLoggerPropensitiesSumToOne(t *testing.T) {
	p := DefaultPricing()
	for seg := range 2 {
		sum := 0.0
		for _, q := range p.PricingLogger(seg) {
			sum += q
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Fatalf("segment %d: logger probabilities sum to %v", seg, sum)
		}
	}
	for _, tr := range p.LogPricing(3, 1000) {
		if tr.Probability <= 0 || tr.Probability > 1 {
			t.Fatalf("propensity %v", tr.Probability)
		}
	}
}

// A learner that has run for a while plays the best price on average: the
// regret of the Thompson learner falls from the first to the last tenth.
func TestPricingRegretFalls(t *testing.T) {
	if testing.Short() {
		t.Skip("plays 20,000 customers")
	}
	res, err := RunPricing(1, 20000)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range res {
		if r.LastRegret > 0.2 {
			t.Errorf("%s: regret %.3f in the last tenth; a learner should be near the best price", r.Name, r.LastRegret)
		}
	}
}

// Too small a bonus leaves LinUCB on a poor price for the scale of the profits;
// the default is the one that works (see docs/usecases.md).
func TestPricingDefaultAlphaBeatsSmallBonus(t *testing.T) {
	if testing.Short() {
		t.Skip("plays 20,000 customers")
	}
	small, err := RunPricingAlpha(1, 20000, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	def, err := RunPricingAlpha(1, 20000, PricingAlpha)
	if err != nil {
		t.Fatal(err)
	}
	var smallRegret, defRegret float64
	for _, r := range small {
		if r.Name == "linucb" {
			smallRegret = r.Regret
		}
	}
	for _, r := range def {
		if r.Name == "linucb" {
			defRegret = r.Regret
		}
	}
	if defRegret >= smallRegret {
		t.Fatalf("LinUCB regret %.3f with the default bonus, %.3f with 0.5", defRegret, smallRegret)
	}
}

func TestPricingOfflineCoversMostTruths(t *testing.T) {
	if testing.Short() {
		t.Skip("bootstraps a log of 20,000")
	}
	p := DefaultPricing()
	trials, err := p.EvaluatePricing(p.LogPricing(1, 20000), 1)
	if err != nil {
		t.Fatal(err)
	}
	covered := 0
	for _, tr := range trials {
		if tr.Truth >= tr.Low && tr.Truth <= tr.Up {
			covered++
		}
	}
	if covered < len(trials)*3/4 {
		t.Fatalf("only %d of %d intervals cover the truth", covered, len(trials))
	}
}

func TestChurnTruthMatchesSimulation(t *testing.T) {
	c := DefaultChurn()
	pol := ChurnPolicies()["20 % to low usage, nothing otherwise"]
	truth := c.Truth(pol)
	rng := rand.New(rand.NewPCG(2, 2))
	const n = 400_000
	sum := 0.0
	for range n {
		tenure, usage := rng.Float64(), rng.Float64()
		x := c.Context(tenure, usage)
		a := 0
		for i, q := range pol(x) {
			if q == 1 {
				a = i
			}
		}
		sum += c.Sample(rng, tenure, usage, a)
	}
	if math.Abs(sum/n-truth) > 0.02 {
		t.Fatalf("simulated value %v, grid truth %v", sum/n, truth)
	}
}

func TestChurnStayIsAProbabilityAndOffersHelp(t *testing.T) {
	c := DefaultChurn()
	for _, tenure := range []float64{0, 0.5, 1} {
		for _, usage := range []float64{0, 0.5, 1} {
			for a := range 3 {
				if p := c.Stay(tenure, usage, a); p <= 0 || p >= 1 {
					t.Fatalf("stay %v at (%v,%v,%d)", p, tenure, usage, a)
				}
			}
			if c.Stay(tenure, usage, 2) < c.Stay(tenure, usage, 0) {
				t.Fatal("a 20 % offer lowers the probability to stay")
			}
		}
	}
}

func TestChurnTargetedLoggerShowsOnlyOneOfferPerCustomer(t *testing.T) {
	c := DefaultChurn()
	rng := rand.New(rand.NewPCG(3, 3))
	for _, tr := range c.Logged(rng, 2000, Targeted) {
		tenure := tr.State[0]
		want := 2.0
		if tenure > 0.5 {
			want = 0
		}
		if tr.Action[0] != want || tr.Probability != 1 {
			t.Fatalf("tenure %v: action %v propensity %v", tenure, tr.Action[0], tr.Probability)
		}
	}
}

func TestInventoryEnvUsesStartStock(t *testing.T) {
	e, err := NewInventoryEnv(DefaultInventory())
	if err != nil {
		t.Fatal(err)
	}
	obs, err := e.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	if want := float64(InventoryStart) / float64(DefaultInventory().Max); obs[0] != want {
		t.Fatalf("start observation %v, want %v", obs[0], want)
	}
	bad := DefaultInventory()
	bad.Max = InventoryStart - 1
	if _, err := NewInventoryEnv(bad); err == nil {
		t.Fatal("a maximum below the start stock accepted")
	}
}

func TestMaintenanceEnvNeedsReset(t *testing.T) {
	e, _ := NewMaintenanceEnv(DefaultMaintenance())
	if _, err := e.Step([]float64{0}); err == nil {
		t.Fatal("step before reset accepted")
	}
	if _, err := NewMaintenanceEnv(Maintenance{Max: 1, WearUp: 2, Gamma: 0.9}); err == nil {
		t.Fatal("wear-up probability above one accepted")
	}
}

func TestHVACEnvErrorsAndObservation(t *testing.T) {
	e, err := NewHVACEnv(DefaultHVAC())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{0.5}); err == nil {
		t.Fatal("step before reset accepted")
	}
	obs, err := e.Reset(rand.New(rand.NewPCG(4, 4)))
	if err != nil {
		t.Fatal(err)
	}
	if len(obs) != 5 || obs[4] != 0 {
		t.Fatalf("observation %v; want five features with the passed share 0 at the start", obs)
	}
	for _, a := range [][]float64{{-0.1}, {1.1}, {math.NaN()}, {0, 0}} {
		if _, err := e.Step(a); err == nil {
			t.Errorf("heater power %v accepted", a)
		}
	}
	st, err := e.Step([]float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if st.Observation[4] != 1/float64(DefaultHVAC().Horizon) {
		t.Fatalf("passed share %v after one hour", st.Observation[4])
	}
	if _, err := NewHVACEnv(HVAC{Horizon: 0, Gain: 1}); err == nil {
		t.Fatal("zero horizon accepted")
	}
}

// The plan from dynamic programming beats the thermostat when both are simulated.
func TestHVACPlanBeatsThermostat(t *testing.T) {
	if testing.Short() {
		t.Skip("simulates 1000 days")
	}
	h := DefaultHVAC()
	plan := SolveHVAC(h)
	e, err := hvacEnv()
	if err != nil {
		t.Fatal(err)
	}
	opt, err := Discounted(e, func(obs []float64) []float64 {
		return []float64{plan.Power(hourOf(obs, h.Horizon), 20+5*obs[0])}
	}, 1000, h.Horizon, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	thermo, err := Discounted(e, func(obs []float64) []float64 {
		if 20+5*obs[0] < h.Comfort {
			return []float64{1}
		}
		return []float64{0}
	}, 1000, h.Horizon, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	if opt.Mean <= thermo.Mean {
		t.Fatalf("plan %v does not beat the thermostat %v", opt.Mean, thermo.Mean)
	}
}

// The simulated value of the plan agrees with its exact value, within the
// simulation's error. This checks the dynamic program against the simulator.
func TestHVACPlanExactValueMatchesSimulation(t *testing.T) {
	if testing.Short() {
		t.Skip("simulates 6000 days")
	}
	h := DefaultHVAC()
	plan := SolveHVAC(h)
	e, err := hvacEnv()
	if err != nil {
		t.Fatal(err)
	}
	sim, err := Discounted(e, func(obs []float64) []float64 {
		return []float64{plan.Power(hourOf(obs, h.Horizon), 20+5*obs[0])}
	}, 6000, h.Horizon, 1, 9)
	if err != nil {
		t.Fatal(err)
	}
	nodes, weights := gaussNodes(hvacNoiseN)
	exact := 0.0
	for j, z := range nodes {
		exact += weights[j] * plan.Value(0, 18+0.5*z)
	}
	if math.Abs(sim.Mean-exact) > 4*sim.StdErr+0.1 {
		t.Fatalf("simulated %v (± %v) against exact %v", sim.Mean, sim.StdErr, exact)
	}
}

func TestDiscountedIsReproducible(t *testing.T) {
	e, _ := NewInventoryEnv(DefaultInventory())
	pol := func([]float64) []float64 { return []float64{2} }
	a, err := Discounted(e, pol, 50, 20, 0.9, 5)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Discounted(e, pol, 50, 20, 0.9, 5)
	if err != nil {
		t.Fatal(err)
	}
	if a != b {
		t.Fatalf("same seed, different scores: %v and %v", a, b)
	}
}
