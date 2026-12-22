// Command bandit-ope learns to choose actions in a contextual bandit with three
// learners, logs the decisions of an epsilon-greedy policy and then judges a
// new policy on that log before it would go live.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand/v2"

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

	// Log the decisions of a fresh epsilon-greedy policy, then judge the
	// Thompson policy, which has learned, on the log without running it.
	logger, err := bandit.NewEpsilonGreedy(bandit.Config{Actions: len(weights), Dim: 3, Seed: *seed + 1}, 0.2)
	if err != nil {
		log.Fatal(err)
	}
	steps, err := transition.NewLog(*logged)
	if err != nil {
		log.Fatal(err)
	}
	record(logger, *logged, *seed+2, steps)
	data := steps.Snapshot()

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

func expected(x []float64, a int) float64 {
	v := 0.0
	for i := range x {
		v += weights[a][i] * x[i]
	}
	return v
}
