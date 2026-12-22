// Command bandit-ope learns to choose actions in a contextual bandit with three
// learners, logs the decisions of an epsilon-greedy policy and then judges a
// new policy on that log before it would go live.
package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"strconv"

	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// weights of four actions over three context features. The best action depends
// on the context.
var weights = [][]float64{
	{1.0, 0.0, 0.2},
	{0.0, 1.0, -0.2},
	{-0.5, -0.5, 0.6},
	{0.4, 0.4, 0.0},
}

func main() {
	rounds := flag.Int("rounds", 4000, "rounds per learner")
	logged := flag.Int("logged", 20000, "logged decisions for the evaluation")
	seed := flag.Uint64("seed", 1, "seed of the run")
	logPath := flag.String("log", "", "evaluate the decisions in this CSV instead of recording new ones (format of examples/bandit-ope/logged.csv in gopher-reward-data)")
	flag.Parse()

	cfg := bandit.Config{Actions: len(weights), Dim: 3, Seed: *seed}
	eg, err := bandit.NewEpsilonGreedy(cfg, 0.1)
	if err != nil {
		log.Fatal(err)
	}
	ucb, err := bandit.NewLinUCB(cfg, 0.5)
	if err != nil {
		log.Fatal(err)
	}
	ts, err := bandit.NewThompson(cfg, 0.5)
	if err != nil {
		log.Fatal(err)
	}

	fmt.Println("regret per round over the last 1000 rounds (0 is perfect):")
	for _, l := range []struct {
		name    string
		learner bandit.Learner
	}{{"epsilon-greedy", eg}, {"linucb", ucb}, {"thompson", ts}} {
		fmt.Printf("  %-15s %.4f\n", l.name, play(l.learner, *rounds, *seed))
	}

	// Log the decisions of a fresh epsilon-greedy policy, or read them from a
	// file, then judge the Thompson policy, which has learned, on the log
	// without running it.
	var data []transition.Transition
	if *logPath != "" {
		data, err = readLog(*logPath)
		if err != nil {
			log.Fatal(err)
		}
	} else {
		logger, err := bandit.NewEpsilonGreedy(bandit.Config{Actions: len(weights), Dim: 3, Seed: *seed + 1}, 0.2)
		if err != nil {
			log.Fatal(err)
		}
		steps, err := transition.NewLog(*logged)
		if err != nil {
			log.Fatal(err)
		}
		record(logger, *logged, *seed+2, steps)
		data = steps.Snapshot()
	}

	target := func(x []float64) []float64 {
		p, err := ts.Probabilities(x)
		if err != nil {
			log.Fatal(err)
		}
		return p
	}
	model, err := ope.FitRewardModel(data, len(weights), 1e-3)
	if err != nil {
		log.Fatal(err)
	}
	opt := ope.Options{Seed: *seed}
	snips, err := ope.SNIPS(data, target, opt)
	if err != nil {
		log.Fatal(err)
	}
	dr, err := ope.DR(data, target, model, opt)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\nvalue of the Thompson policy from %d logged decisions of epsilon-greedy:\n", len(data))
	fmt.Printf("  SNIPS %.3f  95%% [%.3f, %.3f]  effective sample size %.0f\n", snips.Value, snips.Low, snips.High, snips.ESS)
	fmt.Printf("  DR    %.3f  95%% [%.3f, %.3f]\n", dr.Value, dr.Low, dr.High)
}

// play runs learner for rounds rounds and returns the mean regret over the last
// 1000 rounds, measured with the noise-free expected rewards.
func play(l bandit.Learner, rounds int, seed uint64) float64 {
	env, err := envs.NewContextualBandit(weights, 0.1, nil)
	if err != nil {
		log.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 99))
	const window = 1000
	regret := 0.0
	for i := range rounds {
		obs, err := env.Reset(rng)
		if err != nil {
			log.Fatal(err)
		}
		c, err := l.Act(obs)
		if err != nil {
			log.Fatal(err)
		}
		st, err := env.Step([]float64{float64(c.Action)})
		if err != nil {
			log.Fatal(err)
		}
		if err := l.Update(obs, c.Action, st.Reward); err != nil {
			log.Fatal(err)
		}
		if i >= rounds-window {
			best, _ := env.BestAction(obs)
			regret += expected(obs, best) - expected(obs, c.Action)
		}
	}
	return regret / window
}

// record logs decisions of learner l on the bandit into steps.
func record(l bandit.Learner, n int, seed uint64, steps *transition.Log) {
	env, err := envs.NewContextualBandit(weights, 0.1, nil)
	if err != nil {
		log.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 7))
	for range n {
		obs, err := env.Reset(rng)
		if err != nil {
			log.Fatal(err)
		}
		c, err := l.Act(obs)
		if err != nil {
			log.Fatal(err)
		}
		st, err := env.Step([]float64{float64(c.Action)})
		if err != nil {
			log.Fatal(err)
		}
		if err := steps.Append(transition.Transition{
			State:       obs,
			Action:      []float64{float64(c.Action)},
			Reward:      st.Reward,
			NextState:   st.Observation,
			Done:        true,
			Probability: c.Probability,
		}); err != nil {
			log.Fatal(err)
		}
	}
}

// readLog reads logged decisions with the columns x1..x3 (the context), action,
// reward, propensity and next_x1..next_x3 (the context after the step). Other
// columns are ignored.
func readLog(path string) ([]transition.Transition, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	recs, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	if len(recs) < 2 {
		return nil, fmt.Errorf("%s holds no decisions", path)
	}
	col := map[string]int{}
	for i, name := range recs[0] {
		col[name] = i
	}
	need := []string{"x1", "x2", "x3", "action", "reward", "propensity", "next_x1", "next_x2", "next_x3"}
	for _, name := range need {
		if _, ok := col[name]; !ok {
			return nil, fmt.Errorf("%s has no column %q", path, name)
		}
	}
	num := func(rec []string, name string) (float64, error) {
		return strconv.ParseFloat(rec[col[name]], 64)
	}
	out := make([]transition.Transition, 0, len(recs)-1)
	for i, rec := range recs[1:] {
		var t transition.Transition
		var vals [9]float64
		for j, name := range need {
			v, err := num(rec, name)
			if err != nil {
				return nil, fmt.Errorf("%s line %d, column %s: %w", path, i+2, name, err)
			}
			vals[j] = v
		}
		t.State = vals[0:3:3]
		t.Action = []float64{vals[3]}
		t.Reward = vals[4]
		t.Probability = vals[5]
		t.NextState = vals[6:9:9]
		t.Done = true
		out = append(out, t)
	}
	return out, nil
}

func expected(x []float64, a int) float64 {
	v := 0.0
	for i := range x {
		v += weights[a][i] * x[i]
	}
	return v
}
