package usecase

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"sort"
	"testing"
)

// TestUseCaseReport runs the measurements of docs/usecases.md. It is skipped
// unless USECASE_PART names a part (pricing, churn, inventory, maintenance,
// hvac); the output goes to stdout, so `go test -v` shows it.
func TestUseCaseReport(t *testing.T) {
	part := os.Getenv("USECASE_PART")
	if part == "" {
		t.Skip("set USECASE_PART to pricing, churn, inventory, maintenance or hvac")
	}
	switch part {
	case "pricing":
		reportPricing(t)
	case "churn":
		reportChurn(t)
	case "inventory":
		reportMDP(t, "inventory", func(seed uint64) (MDPReport, error) { return RunInventory(seed, 60000, 2000) })
	case "maintenance":
		reportMDP(t, "maintenance", func(seed uint64) (MDPReport, error) { return RunMaintenance(seed, 60000, 2000) })
	case "hvac":
		reportHVAC(t)
	default:
		t.Fatalf("unknown part %q", part)
	}
}

func reportPricing(t *testing.T) {
	p := DefaultPricing()
	fmt.Printf("PRICING optimal value %.4f\n", p.OptimalValue())
	// Exploration sensitivity: seeds 1 to 5 choose, seeds 6 to 10 check.
	for _, seeds := range []struct {
		name   string
		lo, hi uint64
	}{{"tuning seeds 1-5", 1, 5}, {"validation seeds 6-10", 6, 10}} {
		for _, v := range []float64{0.5, 2, 5, 10} {
			regret := map[string][]float64{}
			for seed := seeds.lo; seed <= seeds.hi; seed++ {
				res, err := RunPricingTuned(seed, 20000, v, v)
				if err != nil {
					t.Fatal(err)
				}
				for _, r := range res {
					regret[r.Name] = append(regret[r.Name], r.LastRegret)
				}
			}
			for _, name := range []string{"linucb", "thompson", "epsilon-greedy"} {
				m, s := meanSD(regret[name])
				fmt.Printf("PRICING-REGRET %s bonus/scale=%g %-15s last-tenth %.4f ± %.4f\n", seeds.name, v, name, m, s)
			}
		}
	}
	// The defaults on the validation seeds, for the record.
	for _, name := range []string{"linucb", "thompson", "epsilon-greedy"} {
		var v []float64
		for seed := uint64(6); seed <= 10; seed++ {
			res, err := RunPricing(seed, 20000)
			if err != nil {
				t.Fatal(err)
			}
			for _, r := range res {
				if r.Name == name {
					v = append(v, r.LastRegret)
				}
			}
		}
		m, s := meanSD(v)
		fmt.Printf("PRICING-DEFAULT validation %-15s last-tenth %.4f ± %.4f\n", name, m, s)
	}
	// Offline coverage: many logs of the same logger, with the true values.
	const reps = 60
	type acc struct {
		sumErr, sumSq float64
		covered, n    int
	}
	stats := map[string]*acc{}
	truths := map[string]float64{}
	for rep := range reps {
		trials, err := p.EvaluatePricing(p.LogPricing(uint64(100+rep), 20000), uint64(rep))
		if err != nil {
			t.Fatal(err)
		}
		for _, tr := range trials {
			key := tr.Name + " / " + tr.Estimate
			truths[tr.Name] = tr.Truth
			a := stats[key]
			if a == nil {
				a = &acc{}
				stats[key] = a
			}
			e := tr.Value - tr.Truth
			a.sumErr += e
			a.sumSq += e * e
			a.n++
			if tr.Truth >= tr.Low && tr.Truth <= tr.Up {
				a.covered++
			}
		}
	}
	for _, key := range sortedKeys(stats) {
		a := stats[key]
		fmt.Printf("PRICING-OPE %-45s bias %+.4f rmse %.4f coverage %.2f (%d logs)\n", key,
			a.sumErr/float64(a.n), math.Sqrt(a.sumSq/float64(a.n)), float64(a.covered)/float64(a.n), a.n)
	}
}

func reportChurn(t *testing.T) {
	c := DefaultChurn()
	for _, logger := range []struct {
		name string
		kind Logger
	}{{"randomized", Randomized}, {"targeted", Targeted}} {
		const reps = 100
		pols := ChurnPolicies()
		truths := map[string]float64{}
		for name, pol := range pols {
			truths[name] = c.Truth(pol)
		}
		type acc struct {
			sumErr, sumSq float64
			covered, n    int
		}
		stats := map[string]*acc{}
		for rep := range reps {
			rng := rand.New(rand.NewPCG(uint64(200+rep), 6))
			data := c.Logged(rng, 5000, logger.kind)
			trials, err := EvaluateChurn(data, uint64(rep))
			if err != nil {
				t.Fatal(err)
			}
			for _, tr := range trials {
				key := tr.Policy + " / " + tr.Estimate
				a := stats[key]
				if a == nil {
					a = &acc{}
					stats[key] = a
				}
				e := tr.Value - truths[tr.Policy]
				a.sumErr += e
				a.sumSq += e * e
				a.n++
				if truths[tr.Policy] >= tr.Low && truths[tr.Policy] <= tr.Up {
					a.covered++
				}
			}
		}
		for _, key := range sortedKeys(stats) {
			a := stats[key]
			fmt.Printf("CHURN %s %-60s bias %+.4f rmse %.4f coverage %.2f (%d logs)\n", logger.name, key,
				a.sumErr/float64(a.n), math.Sqrt(a.sumSq/float64(a.n)), float64(a.covered)/float64(a.n), a.n)
		}
	}
}

func reportMDP(t *testing.T, name string, run func(seed uint64) (MDPReport, error)) {
	var opt, learned, baseline, random []float64
	for seed := uint64(1); seed <= 5; seed++ {
		r, err := run(seed)
		if err != nil {
			t.Fatal(err)
		}
		opt = append(opt, r.Optimal)
		learned = append(learned, r.Learned.Mean)
		baseline = append(baseline, r.Baseline.Mean)
		random = append(random, r.Random.Mean)
		fmt.Printf("%s seed %d: optimal %.3f learned %.3f (se %.3f) baseline k=%d %.3f (exact %.3f) random %.3f\n",
			name, seed, r.Optimal, r.Learned.Mean, r.Learned.StdErr, r.BaselineK, r.Baseline.Mean, r.BaselineExact, r.Random.Mean)
	}
	for _, row := range []struct {
		label string
		v     []float64
	}{{"optimal", opt}, {"learned", learned}, {"baseline", baseline}, {"random", random}} {
		m, s := meanSD(row.v)
		fmt.Printf("%s SUMMARY %-9s %.3f ± %.3f (5 seeds)\n", name, row.label, m, s)
	}
}

func reportHVAC(t *testing.T) {
	var opt, sac, thermo, constant, off []float64
	for seed := uint64(1); seed <= 3; seed++ {
		r, err := RunHVAC(seed, 60000, 500)
		if err != nil {
			t.Fatal(err)
		}
		opt = append(opt, r.Optimal.Mean)
		sac = append(sac, r.SAC.Mean)
		thermo = append(thermo, r.Thermostat.Mean)
		constant = append(constant, r.Constant.Mean)
		off = append(off, r.Off.Mean)
		fmt.Printf("hvac seed %d: optimal %.2f (exact %.2f) sac %.2f thermostat %.2f constant %.2f (u=%.2f) off %.2f\n",
			seed, r.Optimal.Mean, r.OptimalExact, r.SAC.Mean, r.Thermostat.Mean, r.Constant.Mean, r.ConstantU, r.Off.Mean)
	}
	for _, row := range []struct {
		label string
		v     []float64
	}{{"optimal", opt}, {"sac", sac}, {"thermostat", thermo}, {"constant", constant}, {"off", off}} {
		m, s := meanSD(row.v)
		fmt.Printf("hvac SUMMARY %-10s %.2f ± %.2f (3 seeds)\n", row.label, m, s)
	}
}

func meanSD(v []float64) (float64, float64) {
	if len(v) == 0 {
		return math.NaN(), math.NaN()
	}
	m := 0.0
	for _, x := range v {
		m += x
	}
	m /= float64(len(v))
	ss := 0.0
	for _, x := range v {
		ss += (x - m) * (x - m)
	}
	if len(v) < 2 {
		return m, 0
	}
	return m, math.Sqrt(ss / float64(len(v)-1))
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}
