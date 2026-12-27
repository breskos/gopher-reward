// Package datatest checks gopher-reward against the data sets of
// gopher-reward-data. Without GOPHER_REWARD_DATA the tests generate the sets
// into a temporary folder with internal/datagen, so they run everywhere outside
// -short. With GOPHER_REWARD_DATA set to a checkout of gopher-reward-data they
// check that checkout instead:
//
//	GOPHER_REWARD_DATA=../gopher-reward-data go test ./internal/datatest
package datatest

import (
	"encoding/csv"
	"encoding/json"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"testing"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/internal/datagen"
	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

var (
	generated    sync.Once
	generatedDir string
	generatedErr error
)

// TestMain removes the data that the tests generate.
func TestMain(m *testing.M) {
	code := m.Run()
	if generatedDir != "" {
		if err := os.RemoveAll(generatedDir); err != nil {
			log.Print(err)
		}
	}
	os.Exit(code)
}

// data returns the root of the data sets: the checkout named by
// GOPHER_REWARD_DATA, or freshly generated sets. It skips in -short mode, where
// the generator's truths take seconds.
func data(t *testing.T) string {
	t.Helper()
	if dir := os.Getenv("GOPHER_REWARD_DATA"); dir != "" {
		return dir
	}
	if testing.Short() {
		t.Skip("the generated data sets take a few seconds")
	}
	generated.Do(func() {
		generatedDir, generatedErr = os.MkdirTemp("", "gopher-reward-data")
		if generatedErr == nil {
			generatedErr = datagen.Write(generatedDir)
		}
	})
	if generatedErr != nil {
		t.Fatal(generatedErr)
	}
	return generatedDir
}

// table reads a CSV file with a header into rows keyed by column name.
func table(t *testing.T, path string) []map[string]float64 {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }() // read-only file
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	header := recs[0]
	rows := make([]map[string]float64, 0, len(recs)-1)
	for i, rec := range recs[1:] {
		row := make(map[string]float64, len(header))
		for j, col := range header {
			v, err := strconv.ParseFloat(rec[j], 64)
			if err != nil {
				t.Fatalf("%s line %d column %s: %v", path, i+2, col, err)
			}
			row[col] = v
		}
		rows = append(rows, row)
	}
	return rows
}

type adTruth struct {
	Values map[string]float64 `json:"values"`
}

// TestAdSelectionEstimatesMatchTruth evaluates three fixed policies on the
// logged ad decisions and compares the estimates with the Monte Carlo truth of
// gopher-reward-data: each error must lie within three standard errors.
func TestAdSelectionEstimatesMatchTruth(t *testing.T) {
	dir := filepath.Join(data(t), "bandit", "ad-selection")
	rows := table(t, filepath.Join(dir, "logged.csv"))
	var truth adTruth
	raw, err := os.ReadFile(filepath.Join(dir, "truth.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &truth); err != nil {
		t.Fatal(err)
	}

	var logged []transition.Transition
	best := map[[3]float64]int{}
	worst := map[[3]float64]int{}
	for _, r := range rows {
		x := [3]float64{r["x1"], r["x2"], r["x3"]}
		best[x] = int(r["best_action"])
		worst[x] = int(r["worst_action"])
		logged = append(logged, transition.Transition{
			State:       x[:],
			Action:      []float64{r["action"]},
			Reward:      r["reward"],
			Done:        true,
			Probability: r["propensity"],
		})
	}

	// The policies look up the action of every logged context. Contexts are
	// unique real numbers, so the lookup is exact.
	onehot := func(a int) []float64 {
		p := make([]float64, 4)
		p[a] = 1
		return p
	}
	lookup := func(m map[[3]float64]int) ope.Probabilities {
		return func(x []float64) []float64 {
			return onehot(m[[3]float64{x[0], x[1], x[2]}])
		}
	}
	policies := map[string]ope.Probabilities{
		"uniform": func([]float64) []float64 { return []float64{.25, .25, .25, .25} },
		"best":    lookup(best),
		"worst":   lookup(worst),
	}
	model, err := ope.FitRewardModel(logged, 4, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	for name, target := range policies {
		want := truth.Values[name]
		snips, err := ope.SNIPS(logged, target, ope.Options{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		dr, err := ope.DR(logged, target, model, ope.Options{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%-8s truth %+.4f  SNIPS %+.4f [%+.4f, %+.4f]  DR %+.4f [%+.4f, %+.4f]  ESS %.0f",
			name, want, snips.Value, snips.Low, snips.High, dr.Value, dr.Low, dr.High, snips.ESS)
		// A 95% half width is about 1.96 standard errors, so 1.5 half widths is a
		// tolerance of about three standard errors per estimate.
		for est, e := range map[string]ope.Estimate{"SNIPS": snips, "DR": dr} {
			half := (e.High - e.Low) / 2
			if math.Abs(e.Value-want) > math.Max(1.5*half, 0.01) {
				t.Errorf("%s %s %.4f, truth %.4f (half width %.4f)", name, est, e.Value, want, half)
			}
		}
	}
}

// TestDriftStreamShowsTheChange checks that the regime change is in the stream
// at the round it promises and that the best action of every row is right.
func TestDriftStreamShowsTheChange(t *testing.T) {
	dir := filepath.Join(data(t), "bandit", "drift")
	rows := table(t, filepath.Join(dir, "stream.csv"))
	if len(rows) != 6000 {
		t.Fatalf("%d rows, want 6000", len(rows))
	}
	for i, r := range rows {
		want := 0.0
		if i >= 3000 {
			want = 1
		}
		if r["regime"] != want {
			t.Fatalf("row %d: regime %v, want %v", i, r["regime"], want)
		}
		best := 0
		for a := 1; a < 4; a++ {
			if r["expected_"+strconv.Itoa(a)] > r["expected_"+strconv.Itoa(best)] {
				best = a
			}
		}
		if float64(best) != r["best_action"] {
			t.Fatalf("row %d: best_action %v, expected %d", i, r["best_action"], best)
		}
	}
}

// TestCartPoleLogsLoadAndMatchTheRule loads the cart-pole logs in the
// transition format, checks their values and that the balancing log follows
// the rule it was made with.
func TestCartPoleLogsLoadAndMatchTheRule(t *testing.T) {
	root := filepath.Join(data(t), "cartpole")
	balance, err := transition.Load(filepath.Join(root, "balance.json"))
	if err != nil {
		t.Fatal(err)
	}
	for i, tr := range balance.Snapshot() {
		want := 0.0
		if tr.State[2]+0.5*tr.State[3] > 0 {
			want = 1
		}
		if tr.Action[0] != want {
			t.Fatalf("transition %d: action %v, the rule says %v", i, tr.Action[0], want)
		}
		if tr.Probability != 1 {
			t.Fatalf("transition %d: probability %v of a deterministic rule", i, tr.Probability)
		}
	}
	random, err := transition.Load(filepath.Join(root, "random.json"))
	if err != nil {
		t.Fatal(err)
	}
	for i, tr := range random.Snapshot() {
		if tr.Probability != 0.5 {
			t.Fatalf("random transition %d: probability %v, want 0.5", i, tr.Probability)
		}
	}
}

// TestShopRewardsMatchTheFormula computes the reward of every shop event with
// gopher-reward's reward functions and compares it with the value that the data
// holds, computed by plain arithmetic.
func TestShopRewardsMatchTheFormula(t *testing.T) {
	rows := table(t, filepath.Join(data(t), "reward", "shop-events.csv"))
	clicks := reward.Func(func(c reward.Context) float64 { return c.Outcome["clicked"] })
	purchases := reward.Func(func(c reward.Context) float64 { return c.Outcome["purchased"] })
	latency := reward.Func(func(c reward.Context) float64 { return c.Outcome["latency_s"] })
	limit, err := reward.NewLimit(func(c reward.Context) float64 { return c.Outcome["price"] }, 50, 0.02)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := reward.NewSum(
		reward.Term{Name: "click", Weight: 1, Reward: clicks},
		reward.Term{Name: "purchase", Weight: 10, Reward: purchases},
		reward.Term{Name: "latency", Weight: -0.01, Reward: latency},
		reward.Term{Name: "price", Weight: 1, Reward: limit},
	)
	if err != nil {
		t.Fatal(err)
	}
	for i, r := range rows {
		c := reward.Context{Outcome: map[string]float64{
			"clicked": r["clicked"], "purchased": r["purchased"],
			"latency_s": r["latency_s"], "price": r["price"],
		}}
		if got := sum.Score(c); math.Abs(got-r["reward"]) > 1e-9 {
			t.Fatalf("event %d: reward %v, data says %v", i, got, r["reward"])
		}
	}
}
