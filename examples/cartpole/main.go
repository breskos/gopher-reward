// Command cartpole runs two policies on the cart-pole environment: a random
// one, which falls within a few dozen steps, and a heuristic that pushes
// towards the side the pole leans to, which balances it for the full 500
// steps. The steps of the heuristic are saved as a log of transitions.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/transition"
)

func main() {
	episodes := flag.Int("episodes", 100, "episodes per policy")
	seed := flag.Uint64("seed", 1, "seed of the runs")
	out := flag.String("out", "cartpole-transitions.json", "where to save the transitions of the heuristic")
	flag.Parse()

	ctx := context.Background()
	rng := rand.New(rand.NewPCG(*seed, 2))
	random := func([]float64) []float64 { return []float64{float64(rng.IntN(2))} }
	balance := func(obs []float64) []float64 {
		if obs[2]+0.5*obs[3] > 0 {
			return []float64{1}
		}
		return []float64{0}
	}

	env, err := envs.NewCartPole(nil)
	if err != nil {
		log.Fatal(err)
	}
	randomSummary, err := eval.Run(ctx, env, random, eval.Config{Episodes: *episodes, Seed: *seed})
	if err != nil {
		log.Fatal(err)
	}

	steps, err := transition.NewLog(*episodes * 500)
	if err != nil {
		log.Fatal(err)
	}
	balanceSummary, err := eval.Run(ctx, env, balance, eval.Config{Episodes: *episodes, Seed: *seed, Log: steps})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("random policy:    mean return %6.1f, mean length %6.1f\n",
		randomSummary.MeanReturn, randomSummary.MeanLength)
	fmt.Printf("balancing policy: mean return %6.1f, mean length %6.1f\n",
		balanceSummary.MeanReturn, balanceSummary.MeanLength)

	if err := transition.Save(*out, steps); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("saved %d transitions to %s\n", steps.Len(), *out)
}
