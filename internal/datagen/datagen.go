// Package datagen writes the reproducible data sets of gopher-reward-data:
// logged bandit decisions with their true policy values, a drifting bandit
// stream, cart-pole trajectories and shop events with their rewards.
//
// Every file is a pure function of the seeds in this package. The true values
// are computed independently of the estimators they are used to test. Run it
// with the command in internal/cmd/gendata.
package datagen

import (
	"encoding/csv"
	"encoding/json"
	"fmt"
	"github.com/breskos/gopher-reward/internal/must"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"

	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

// adWeights are the linear rewards of four ads over three context features.
var adWeights = [][]float64{
	{1.0, 0.0, 0.2},
	{0.0, 1.0, -0.2},
	{-0.5, -0.5, 0.6},
	{0.4, 0.4, 0.0},
}

// driftWeights are the rewards before and after the drift at round driftRound.
var driftWeights = [2][][]float64{
	{{1.0, 0.0, 0.2}, {0.0, 1.0, -0.2}, {-0.5, -0.5, 0.6}, {0.4, 0.4, 0.0}},
	{{-1.0, 0.0, -0.2}, {0.0, -1.0, 0.2}, {0.5, 0.5, -0.6}, {0.4, 0.4, 0.0}},
}

const (
	adLogged   = 20000
	adEpsilon  = 0.2
	adNoise    = 0.1
	adSeed     = 1
	driftRound = 3000
	driftRows  = 6000
	driftSeed  = 2
	cartSteps  = 1000
	cartSeed   = 2
	shopEvents = 2000
	shopSeed   = 4
)

// truthCount is the number of contexts the true values are averaged over. It is
// a variable so that the short test can write every set with fewer.
var truthCount = 4_000_000

// Write writes every data set of gopher-reward-data below out.
func Write(out string) error {
	for _, step := range []func() error{
		func() error { return writeAdSelection(filepath.Join(out, "bandit", "ad-selection")) },
		func() error { return writeDrift(filepath.Join(out, "bandit", "drift")) },
		func() error { return writeCartPole(filepath.Join(out, "cartpole")) },
		func() error { return writeShop(filepath.Join(out, "reward")) },
		func() error { return writeBuilt(out) },
		func() error { return writeBanditExample(filepath.Join(out, "examples", "bandit-ope")) },
		func() error { return writePricing(filepath.Join(out, "pricing")) },
		func() error { return writeChurn(filepath.Join(out, "churn")) },
		func() error { return writeInventory(filepath.Join(out, "inventory")) },
		func() error { return writeMaintenance(filepath.Join(out, "maintenance")) },
		func() error { return writeHVAC(filepath.Join(out, "hvac")) },
	} {
		if err := step(); err != nil {
			return err
		}
	}
	return nil
}

// The file system operations of the writers. Tests replace them to inject failures.
var (
	createFile  = os.Create
	writeFileAt = os.WriteFile
	makeDir     = os.MkdirAll
)

func mkdir(dir string) error { return makeDir(dir, 0o755) }

// context draws a context uniformly from [-1, 1]³.
func context(rng *rand.Rand) []float64 {
	return []float64{rng.Float64()*2 - 1, rng.Float64()*2 - 1, rng.Float64()*2 - 1}
}

func linear(w [][]float64, x []float64, a int) float64 {
	v := 0.0
	for i := range x {
		v += w[a][i] * x[i]
	}
	return v
}

func argmaxOf(w [][]float64, x []float64) int {
	best := 0
	for a := range w {
		if linear(w, x, a) > linear(w, x, best) {
			best = a
		}
	}
	return best
}

func argminOf(w [][]float64, x []float64) int {
	worst := 0
	for a := range w {
		if linear(w, x, a) < linear(w, x, worst) {
			worst = a
		}
	}
	return worst
}

// logProbs are the probabilities of the epsilon-greedy logging policy.
func logProbs(w [][]float64, x []float64, eps float64) []float64 {
	p := make([]float64, len(w))
	for a := range p {
		p[a] = eps / float64(len(w))
	}
	p[argmaxOf(w, x)] += 1 - eps
	return p
}

// truthValue computes the expected reward per step of a policy by plain Monte
// Carlo over contexts, without any gopher-reward code.
func truthValue(w [][]float64, policy func(x []float64) []float64, seed uint64) float64 {
	rng := rand.New(rand.NewPCG(seed, 1234))
	sum := 0.0
	for range truthCount {
		x := context(rng)
		p := policy(x)
		for a := range p {
			sum += p[a] * linear(w, x, a)
		}
	}
	return sum / float64(truthCount)
}

type adTruth struct {
	Description string             `json:"description"`
	Contexts    int                `json:"monte_carlo_contexts"`
	Values      map[string]float64 `json:"values"`
	Logging     string             `json:"logging_policy"`
}

func writeAdSelection(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(adSeed, 17))
	env, err := envs.NewContextualBandit(adWeights, adNoise, nil)
	must.OK(err)
	erng := rand.New(rand.NewPCG(adSeed, 99))

	f, err := createFile(filepath.Join(dir, "logged.csv"))
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }() // writes are flushed and checked above
	cw := csv.NewWriter(f)
	if err := cw.Write([]string{"round", "x1", "x2", "x3", "action", "reward", "propensity", "expected_reward", "best_action", "worst_action"}); err != nil {
		return err
	}
	for i := range adLogged {
		obs, err := env.Reset(erng)
		must.OK(err)
		p := logProbs(adWeights, obs, adEpsilon)
		a := sampleIndex(rng, p)
		st, err := env.Step([]float64{float64(a)})
		must.OK(err)
		row := []string{strconv.Itoa(i), ftoa(obs[0]), ftoa(obs[1]), ftoa(obs[2]), strconv.Itoa(a),
			ftoa(st.Reward), ftoa(p[a]), ftoa(linear(adWeights, obs, a)),
			strconv.Itoa(argmaxOf(adWeights, obs)), strconv.Itoa(argminOf(adWeights, obs))}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		return err
	}

	uniform := func([]float64) []float64 { return []float64{.25, .25, .25, .25} }
	best := func(x []float64) []float64 {
		p := make([]float64, 4)
		p[argmaxOf(adWeights, x)] = 1
		return p
	}
	worst := func(x []float64) []float64 {
		w := 0
		for a := range adWeights {
			if linear(adWeights, x, a) < linear(adWeights, x, w) {
				w = a
			}
		}
		p := make([]float64, 4)
		p[w] = 1
		return p
	}
	truth := adTruth{
		Description: "Expected reward per round of three fixed policies on the ad-selection bandit. Estimated by Monte Carlo over independent contexts; the noise of the reward has mean zero.",
		Contexts:    truthCount,
		Values: map[string]float64{
			"uniform": truthValue(adWeights, uniform, 1),
			"best":    truthValue(adWeights, best, 2),
			"worst":   truthValue(adWeights, worst, 3),
		},
		Logging: fmt.Sprintf("epsilon-greedy with epsilon %.2f on the true best action", adEpsilon),
	}
	return writeJSON(filepath.Join(dir, "truth.json"), truth)
}

type driftTruth struct {
	Description string  `json:"description"`
	DriftRound  int     `json:"drift_round"`
	Noise       float64 `json:"noise"`
	Rows        int     `json:"rows"`
}

func writeDrift(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(driftSeed, 5))
	f, err := createFile(filepath.Join(dir, "stream.csv"))
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }() // writes are flushed and checked above
	cw := csv.NewWriter(f)
	header := []string{"round", "regime", "x1", "x2", "x3", "expected_0", "expected_1", "expected_2", "expected_3", "best_action"}
	if err := cw.Write(header); err != nil {
		return err
	}
	for i := range driftRows {
		regime := 0
		if i >= driftRound {
			regime = 1
		}
		w := driftWeights[regime]
		x := context(rng)
		row := []string{strconv.Itoa(i), strconv.Itoa(regime), ftoa(x[0]), ftoa(x[1]), ftoa(x[2])}
		for a := range w {
			row = append(row, ftoa(linear(w, x, a)))
		}
		row = append(row, strconv.Itoa(argmaxOf(w, x)))
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "truth.json"), driftTruth{
		Description: "Stream of contexts with the noise-free expected reward of every ad. The regime changes from 0 to 1 at drift_round; add noise with the given standard deviation to simulate bandit feedback.",
		DriftRound:  driftRound,
		Noise:       adNoise,
		Rows:        driftRows,
	})
}

// writeCartPole logs balancing and random episodes in the transition format of
// gopher-reward.
func writeCartPole(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	balance := func(obs []float64) []float64 {
		if obs[2]+0.5*obs[3] > 0 {
			return []float64{1}
		}
		return []float64{0}
	}
	rng := rand.New(rand.NewPCG(cartSeed, 3))
	random := func([]float64) []float64 { return []float64{float64(rng.IntN(2))} }
	if err := saveEpisodes(filepath.Join(dir, "balance.json"), balance, 1, 2, cartSeed); err != nil {
		return err
	}
	return saveEpisodes(filepath.Join(dir, "random.json"), random, 0.5, 10, cartSeed+1)
}

// saveEpisodes logs episodes of policy. probability is the probability the
// policy gave every logged action: 1 for a deterministic policy, 1/2 for a
// uniform choice between two actions.
func saveEpisodes(path string, policy func([]float64) []float64, probability float64, episodes int, seed uint64) error {
	e, err := envs.NewCartPole(nil)
	must.OK(err)
	trans, err := transition.NewLog(episodes * cartSteps)
	must.OK(err)
	rng := rand.New(rand.NewPCG(seed, 7))
	for range episodes {
		obs, err := e.Reset(rng)
		must.OK(err)
		for steps := 0; steps < cartSteps; steps++ {
			a := policy(obs)
			st, err := e.Step(a)
			if err != nil {
				return err
			}
			if err := trans.Append(transition.Transition{
				State: obs, Action: a, Reward: st.Reward, NextState: st.Observation,
				Done: st.Done(), Probability: probability,
			}); err != nil {
				return err
			}
			obs = st.Observation
			if st.Done() {
				break
			}
		}
	}
	return transition.Save(path, trans)
}

type shopTruth struct {
	Description string  `json:"description"`
	Events      int     `json:"events"`
	Formula     string  `json:"formula"`
	Budget      float64 `json:"price_budget"`
}

// writeShop writes events with their outcomes and the reward computed by the
// formula in shopTruth, by plain arithmetic.
func writeShop(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(shopSeed, 9))
	f, err := createFile(filepath.Join(dir, "shop-events.csv"))
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }() // writes are flushed and checked above
	cw := csv.NewWriter(f)
	if err := cw.Write([]string{"event", "clicked", "purchased", "latency_s", "price", "reward"}); err != nil {
		return err
	}
	const budget = 50.0
	for i := range shopEvents {
		clicked := 0
		if rng.Float64() < 0.3 {
			clicked = 1
		}
		purchased := 0
		if clicked == 1 && rng.Float64() < 0.2 {
			purchased = 1
		}
		latency := rng.Float64() * 5
		price := rng.Float64() * 100
		// reward = 1·clicked + 10·purchased − 0.01·latency − 0.02·max(0, price − 50)
		r := 1*float64(clicked) + 10*float64(purchased) - 0.01*latency - 0.02*math.Max(0, price-budget)
		row := []string{strconv.Itoa(i), strconv.Itoa(clicked), strconv.Itoa(purchased), ftoa(latency), ftoa(price), ftoa(r)}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	if err := cw.Error(); err != nil {
		return err
	}
	return writeJSON(filepath.Join(dir, "truth.json"), shopTruth{
		Description: "Shop events with a click and purchase outcome, latency and price. The reward is computed by plain arithmetic, independently of gopher-reward.",
		Events:      shopEvents,
		Formula:     "reward = clicked + 10·purchased − 0.01·latency_s − 0.02·max(0, price − 50)",
		Budget:      budget,
	})
}

func sampleIndex(rng *rand.Rand, p []float64) int {
	u := rng.Float64()
	acc := 0.0
	for a, v := range p {
		acc += v
		if u < acc {
			return a
		}
	}
	return len(p) - 1
}

// ftoa writes the shortest decimal that reads back as the same float, so
// recomputed values match the stored ones exactly.
func ftoa(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

func writeJSON(path string, v any) error {
	if err := mkdir(filepath.Dir(path)); err != nil {
		return err
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return writeFileAt(path, append(b, '\n'), 0o644)
}

// writeBanditExample logs the decisions that the bandit-ope example records
// with its default flags: an epsilon-greedy logger with epsilon 0.2 and seed 2
// on 20,000 contexts drawn with seed 3. The example reads the file with -log.
func writeBanditExample(dir string) error {
	if err := mkdir(dir); err != nil {
		return err
	}
	logger, err := bandit.NewEpsilonGreedy(bandit.Config{Actions: len(adWeights), Dim: 3, Seed: 2}, 0.2)
	must.OK(err)
	env, err := envs.NewContextualBandit(adWeights, adNoise, nil)
	must.OK(err)
	rng := rand.New(rand.NewPCG(3, 7))

	f, err := createFile(filepath.Join(dir, "logged.csv"))
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }() // writes are flushed and checked below
	cw := csv.NewWriter(f)
	header := []string{"round", "x1", "x2", "x3", "action", "reward", "propensity", "expected_reward",
		"next_x1", "next_x2", "next_x3"}
	if err := cw.Write(header); err != nil {
		return err
	}
	for i := range 20000 {
		obs, err := env.Reset(rng)
		must.OK(err)
		c, err := logger.Act(obs)
		must.OK(err)
		st, err := env.Step([]float64{float64(c.Action)})
		must.OK(err)
		row := []string{strconv.Itoa(i), ftoa(obs[0]), ftoa(obs[1]), ftoa(obs[2]), strconv.Itoa(c.Action),
			ftoa(st.Reward), ftoa(c.Probability), ftoa(linear(adWeights, obs, c.Action)),
			ftoa(st.Observation[0]), ftoa(st.Observation[1]), ftoa(st.Observation[2])}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}
