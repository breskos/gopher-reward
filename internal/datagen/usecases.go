package datagen

import (
	"encoding/csv"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"

	"sort"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/usecase"
	"github.com/breskos/gopher-reward/transition"
)

// Seeds and sizes of the use-case data sets.
const (
	pricingRows    = 20000
	pricingSeed    = 5
	churnRows      = 10000
	churnSeed      = 6
	inventoryTrips = 100
	inventoryLen   = 200
	inventorySeed  = 7
	maintTrips     = 100
	maintLen       = 200
	maintSeed      = 8
	hvacDays       = 20
	hvacSeed       = 9
)

// writeCSV writes header and rows to path, and reports the first error of the file.
func writeCSV(path string, header []string, rows [][]string) (err error) {
	if err := mkdir(filepath.Dir(path)); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); err == nil {
			err = cerr
		}
	}()
	cw := csv.NewWriter(f)
	if err := cw.Write(header); err != nil {
		return err
	}
	if err := cw.WriteAll(rows); err != nil {
		return err
	}
	cw.Flush()
	return cw.Error()
}

func fstr(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

// transitionRows turns logged transitions with one-dimensional actions into CSV rows.
func transitionRows(data []transition.Transition, features int) (header []string, rows [][]string) {
	header = []string{}
	for j := range features {
		header = append(header, fmt.Sprintf("x%d", j+1))
	}
	header = append(header, "action", "reward", "propensity")
	for _, t := range data {
		row := []string{}
		for _, v := range t.State {
			row = append(row, fstr(v))
		}
		row = append(row, fstr(t.Action[0]), fstr(t.Reward), fstr(t.Probability))
		rows = append(rows, row)
	}
	return header, rows
}

// writePricing writes the pricing log and the exact values of its candidates.
func writePricing(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	p := usecase.DefaultPricing()
	data := p.LogPricing(pricingSeed, pricingRows)
	header, rows := transitionRows(data, 2)
	if err := writeCSV(filepath.Join(dir, "logged.csv"), header, rows); err != nil {
		return err
	}
	type candidate struct {
		Name  string  `json:"name"`
		Truth float64 `json:"truth"`
	}
	var cands []candidate
	for _, c := range p.PricingCandidates() {
		cands = append(cands, candidate{Name: c.Name, Truth: p.Value(c.Probs)})
	}
	expected := make([][]float64, 2)
	for seg := range 2 {
		for a := range p.Actions() {
			expected[seg] = append(expected[seg], p.Profit(seg, a))
		}
	}
	return writeJSON(filepath.Join(dir, "truth.json"), map[string]any{
		"prices":          p.Prices,
		"intercept":       p.Intercept,
		"slope":           p.Slope,
		"expected_profit": expected,
		"best_arm":        []int{p.BestArm(0), p.BestArm(1)},
		"optimal_value":   p.OptimalValue(),
		"logger":          "0.7 on the preferred price (6 for segment 0, 4 for segment 1), 0.3 spread uniformly",
		"candidates":      cands,
	})
}

// writeChurn writes the randomized and the targeted logs of the churn use case and the true values of the target policies.
func writeChurn(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	c := usecase.DefaultChurn()
	rand1 := rand.New(rand.NewPCG(churnSeed, 1))
	header, rows := transitionRows(c.Logged(rand1, churnRows, usecase.Randomized), 2)
	if err := writeCSV(filepath.Join(dir, "logged.csv"), header, rows); err != nil {
		return err
	}
	rand2 := rand.New(rand.NewPCG(churnSeed, 2))
	header, rows = transitionRows(c.Logged(rand2, churnRows, usecase.Targeted), 2)
	if err := writeCSV(filepath.Join(dir, "logged-targeted.csv"), header, rows); err != nil {
		return err
	}
	type truth struct {
		Policy string  `json:"policy"`
		Value  float64 `json:"truth"`
	}
	var ts []truth
	for name, pol := range usecase.ChurnPolicies() {
		ts = append(ts, truth{Policy: name, Value: c.Truth(pol)})
	}
	sort.Slice(ts, func(i, j int) bool { return ts[i].Policy < ts[j].Policy })
	return writeJSON(filepath.Join(dir, "truth.json"), map[string]any{
		"b0": c.B0, "b1": c.B1, "b2": c.B2,
		"effect": c.Effect, "cost": c.Cost, "margin": c.Margin,
		"logger_randomized": "uniform over three offers, propensity 1/3",
		"logger_targeted":   "nothing above tenure 0.5, 20 % below; propensity 1",
		"policies":          ts,
	})
}

// writeInventory writes logged trajectories of a base-stock policy and the
// exact optimal values and policy of the use case.
func writeInventory(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	in := usecase.DefaultInventory()
	values, policy, err := in.Solve()
	if err != nil {
		return err
	}
	base := in.BaseStock(4)
	logged, err := simulateTrips(func() (envStepper, error) { return usecase.NewInventoryEnv(in) },
		func(obs []float64) float64 { return float64(base[int(obs[0]*float64(in.Max)+0.5)]) },
		inventoryTrips, inventoryLen, inventorySeed)
	if err != nil {
		return err
	}
	if err := writeCSV(filepath.Join(dir, "trajectories.csv"),
		[]string{"trip", "period", "stock", "order", "reward", "next_stock"}, logged); err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "truth.json"), map[string]any{
		"max": in.Max, "max_order": in.MaxOrder, "demand": in.Demand,
		"order_cost": in.OrderCost, "hold_cost": in.HoldCost, "short_cost": in.ShortCost,
		"gamma":          in.Gamma,
		"optimal_values": values,
		"optimal_order":  policy,
		"base_stock":     4,
		"start_stock":    usecase.InventoryStart,
	})
}

// writeMaintenance writes logged trajectories of a logger that services at
// wear 5 with probability 0.8 and chooses uniformly otherwise, and the exact
// values and optimal policy.
func writeMaintenance(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	m := usecase.DefaultMaintenance()
	values, policy, err := m.Solve()
	if err != nil {
		return err
	}
	thr := m.Threshold(5)
	rng := rand.New(rand.NewPCG(maintSeed, 3))
	logged, err := simulateTrips(func() (envStepper, error) { return usecase.NewMaintenanceEnv(m) },
		func(obs []float64) float64 {
			w := int(obs[0]*float64(m.Max) + 0.5)
			if rng.Float64() < 0.8 {
				return float64(thr[w])
			}
			return float64(rng.IntN(2))
		}, maintTrips, maintLen, maintSeed)
	if err != nil {
		return err
	}
	if err := writeCSV(filepath.Join(dir, "trajectories.csv"),
		[]string{"trip", "period", "wear", "action", "reward", "next_wear"}, logged); err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "truth.json"), map[string]any{
		"max": m.Max, "profit": m.Profit, "wear": m.Wear, "base_fail": m.BaseFail,
		"wear_fail": m.WearFail, "wear_up": m.WearUp, "fail_cost": m.FailCost,
		"service_cost": m.ServiceCost, "gamma": m.Gamma,
		"optimal_values": values, "optimal_action": policy,
	})
}

// writeHVAC writes twenty days of the thermostat in the room and the exact
// value of the optimal plan from midnight at 18 °C.
func writeHVAC(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	h := usecase.DefaultHVAC()
	plan := usecase.SolveHVAC(h)
	e, err := usecase.NewHVACEnv(h)
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(hvacSeed, 4))
	var rows [][]string
	for day := range hvacDays {
		obs, err := e.Reset(rng)
		if err != nil {
			return err
		}
		for hour := range h.Horizon {
			temp := 20 + 5*obs[0]
			u := 0.0
			if temp < h.Comfort {
				u = 1
			}
			st, err := e.Step([]float64{u})
			if err != nil {
				return err
			}
			rows = append(rows, []string{
				strconv.Itoa(day), strconv.Itoa(hour), fstr(temp), fstr(usecase.Outdoor(float64(hour))),
				fstr(u), fstr(20 + 5*st.Observation[0]), fstr(st.Reward),
			})
			obs = st.Observation
		}
	}
	if err := writeCSV(filepath.Join(dir, "trajectories.csv"),
		[]string{"day", "hour", "room", "outdoor", "power", "next_room", "reward"}, rows); err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "truth.json"), map[string]any{
		"horizon": h.Horizon, "comfort": h.Comfort, "energy_cost": h.EnergyCost,
		"leak": h.Leak, "gain": h.Gain, "noise": h.Noise,
		"start_room":          "18 °C, noise 0.5",
		"optimal_value_exact": plan.Value(0, 18),
		"logger":              "thermostat: full power below 21 °C, off otherwise",
	})
}

// envStepper is the part of an environment that simulateTrips uses.
type envStepper interface {
	Reset(rng *rand.Rand) ([]float64, error)
	Step(action []float64) (env.Step, error)
}

// simulateTrips runs trips of length steps with the policy and returns CSV rows
// of trip, period, state, action, reward and next state, all in the state's
// first coordinate. Nothing here is random except through the seeds.
func simulateTrips(mk func() (envStepper, error), act func(obs []float64) float64, trips, steps int, seed uint64) ([][]string, error) {
	e, err := mk()
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed, 21))
	var rows [][]string
	for trip := range trips {
		obs, err := e.Reset(rng)
		if err != nil {
			return nil, err
		}
		for period := range steps {
			a := act(obs)
			st, err := e.Step([]float64{a})
			if err != nil {
				return nil, err
			}
			rows = append(rows, []string{
				strconv.Itoa(trip), strconv.Itoa(period), fstr(obs[0]), fstr(a), fstr(st.Reward), fstr(st.Observation[0]),
			})
			obs = st.Observation
		}
	}
	return rows, nil
}
