package datatest

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-reward/internal/usecase"
)

// readTruth decodes a truth file into v.
func readTruth(t *testing.T, path string, v any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// The pricing log follows its logger: the propensity of every logged price is
// the logger's probability of that price for the segment, and the profit is the
// price if the customer bought, else zero.
func TestPricingLogFollowsTheLogger(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "pricing", "logged.csv"))
	if len(rows) != 20000 {
		t.Fatalf("%d decisions, want 20000", len(rows))
	}
	p := usecase.DefaultPricing()
	for i, r := range rows {
		seg, arm := int(r["x2"]), int(r["action"])
		want := p.PricingLogger(seg)[arm]
		if math.Abs(r["propensity"]-want) > 1e-12 {
			t.Fatalf("row %d: propensity %v, the logger gives %v", i, r["propensity"], want)
		}
		if r["reward"] != 0 && r["reward"] != p.Prices[arm] {
			t.Fatalf("row %d: profit %v for price %v", i, r["reward"], p.Prices[arm])
		}
	}
}

// The stored values of the pricing candidates equal the simulator's values.
func TestPricingTruthMatchesTheSimulator(t *testing.T) {
	var truth struct {
		OptimalValue float64 `json:"optimal_value"`
		Candidates   []struct {
			Name  string  `json:"name"`
			Truth float64 `json:"truth"`
		} `json:"candidates"`
	}
	readTruth(t, filepath.Join(data(t), "pricing", "truth.json"), &truth)
	p := usecase.DefaultPricing()
	if math.Abs(truth.OptimalValue-p.OptimalValue()) > 1e-12 {
		t.Fatalf("optimal value %v, simulator %v", truth.OptimalValue, p.OptimalValue())
	}
	cands := p.PricingCandidates()
	if len(truth.Candidates) != len(cands) {
		t.Fatalf("%d candidates stored, %d in the simulator", len(truth.Candidates), len(cands))
	}
	for i, c := range cands {
		if truth.Candidates[i].Name != c.Name || math.Abs(truth.Candidates[i].Truth-p.Value(c.Probs)) > 1e-12 {
			t.Fatalf("candidate %q: stored %+v", c.Name, truth.Candidates[i])
		}
	}
}

// The churn logs follow their loggers: uniform propensities of 1/3 for the
// randomized log, and the fixed targeting rule with propensity 1 for the targeted one.
func TestChurnLogsFollowTheirLoggers(t *testing.T) {
	dir := filepath.Join(data(t), "churn")
	for _, f := range []string{"logged.csv", "logged-targeted.csv"} {
		rows := table(t, filepath.Join(dir, f))
		if len(rows) != 10000 {
			t.Fatalf("%s: %d decisions, want 10000", f, len(rows))
		}
		for i, r := range rows {
			if f == "logged.csv" && math.Abs(r["propensity"]-1.0/3) > 1e-12 {
				t.Fatalf("%s row %d: propensity %v", f, i, r["propensity"])
			}
			if f == "logged-targeted.csv" {
				want := 2.0
				if r["x1"] > 0.5 {
					want = 0
				}
				if r["action"] != want || r["propensity"] != 1 {
					t.Fatalf("%s row %d: action %v propensity %v", f, i, r["action"], r["propensity"])
				}
			}
			if r["reward"] != 0 && r["reward"] != 10 && r["reward"] != 9 && r["reward"] != 7.5 {
				t.Fatalf("%s row %d: reward %v is not a margin less an offer cost", f, i, r["reward"])
			}
		}
	}
}

// The stored optimal values of the inventory and the maintenance use cases solve
// their Bellman equations exactly, with the stored actions as the maximisers.
func TestOptimalValuesSatisfyBellman(t *testing.T) {
	var inv struct {
		Values []float64 `json:"optimal_values"`
		Order  []int     `json:"optimal_order"`
	}
	readTruth(t, filepath.Join(data(t), "inventory", "truth.json"), &inv)
	in := usecase.DefaultInventory()
	checkBellman(t, "inventory", inv.Values, inv.Order, in.Max+1, in.MaxOrder+1, in.Model(), in.Gamma)

	var mt struct {
		Values []float64 `json:"optimal_values"`
		Action []int     `json:"optimal_action"`
	}
	readTruth(t, filepath.Join(data(t), "maintenance", "truth.json"), &mt)
	m := usecase.DefaultMaintenance()
	checkBellman(t, "maintenance", mt.Values, mt.Action, m.Max+1, 2, m.Model(), m.Gamma)
}

func checkBellman(t *testing.T, name string, values []float64, policy []int, states, actions int, model usecase.Model, gamma float64) {
	t.Helper()
	if len(values) != states || len(policy) != states {
		t.Fatalf("%s: %d values and %d actions for %d states", name, len(values), len(policy), states)
	}
	for s := range states {
		best, arg := math.Inf(-1), -1
		for a := range actions {
			r, outs := model(s, a)
			q := r
			for _, o := range outs {
				q += gamma * o.Prob * values[o.Next]
			}
			if q > best+1e-12 {
				best, arg = q, a
			}
		}
		if math.Abs(best-values[s]) > 1e-6 {
			t.Fatalf("%s state %d: stored value %v, Bellman maximum %v", name, s, values[s], best)
		}
		r, outs := model(s, policy[s])
		q := r
		for _, o := range outs {
			q += gamma * o.Prob * values[o.Next]
		}
		if math.Abs(q-best) > 1e-6 {
			t.Fatalf("%s state %d: stored action %d gives %v, the best action gives %v (%d)", name, s, policy[s], q, best, arg)
		}
	}
}

// The inventory trajectories follow the base-stock rule they were logged with
// and pay the costs of the use case, with the stock fractions on the grid of the maximum.
func TestInventoryTrajectoriesFollowTheRule(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "inventory", "trajectories.csv"))
	if len(rows) != 20000 {
		t.Fatalf("%d periods, want 20000", len(rows))
	}
	in := usecase.DefaultInventory()
	for i, r := range rows {
		stock := int(math.Round(r["stock"] * float64(in.Max)))
		want := min(max(4-stock, 0), in.MaxOrder)
		if int(r["order"]) != want {
			t.Fatalf("row %d: order %v at stock %d, the base-stock rule gives %d", i, r["order"], stock, want)
		}
		next := int(math.Round(r["next_stock"] * float64(in.Max)))
		if next < 0 || next > in.Max {
			t.Fatalf("row %d: next stock %d out of range", i, next)
		}
		if r["reward"] > 0 {
			t.Fatalf("row %d: a cost turned into a reward %v", i, r["reward"])
		}
	}
}

// The maintenance trajectories pay a service cost for a service and a
// production profit or a failure cost otherwise.
func TestMaintenanceTrajectoriesPayTheRightCost(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "maintenance", "trajectories.csv"))
	if len(rows) != 20000 {
		t.Fatalf("%d periods, want 20000", len(rows))
	}
	m := usecase.DefaultMaintenance()
	for i, r := range rows {
		w := int(math.Round(r["wear"] * float64(m.Max)))
		switch {
		case r["action"] == 1:
			if r["reward"] != -m.ServiceCost {
				t.Fatalf("row %d: service paid %v", i, r["reward"])
			}
		case r["reward"] == -m.FailCost:
		default:
			want := m.Profit - m.Wear*float64(w)
			if math.Abs(r["reward"]-want) > 1e-9 {
				t.Fatalf("row %d: profit %v at wear %d, want %v", i, r["reward"], w, want)
			}
		}
	}
}

// The HVAC trajectories are the thermostat's days: the reward is the energy
// and comfort cost of the hour, and the room moves by the model up to the noise.
func TestHVACTrajectoriesFollowTheModel(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "hvac", "trajectories.csv"))
	if len(rows) != 20*48 {
		t.Fatalf("%d hours, want 960", len(rows))
	}
	h := usecase.DefaultHVAC()
	for i, r := range rows {
		u := r["power"]
		next := r["next_room"]
		if want := -(h.EnergyCost*u + (next-h.Comfort)*(next-h.Comfort)); math.Abs(r["reward"]-want) > 1e-9 {
			t.Fatalf("row %d: reward %v, the cost of the hour is %v", i, r["reward"], want)
		}
		mean := r["room"] + h.Leak*(r["outdoor"]-r["room"]) + h.Gain*u
		if math.Abs(next-mean) > 6*h.Noise {
			t.Fatalf("row %d: room moved to %v, the model's mean is %v", i, next, mean)
		}
	}
}
