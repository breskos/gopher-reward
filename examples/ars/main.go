// Command ars trains a linear policy on the cart-pole with augmented random
// search, one environment per worker, and evaluates the policy it returns.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/ars"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

func main() {
	iterations := flag.Int("iterations", 300, "updates of the search")
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	workers := make([]env.Env, 4)
	for i := range workers {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			log.Fatal(err)
		}
		workers[i] = e
	}
	res, err := ars.Train(ctx, workers, ars.Config{Iterations: *iterations, Seed: *seed}, nil)
	if err != nil {
		log.Fatal(err)
	}
	e, err := envs.NewCartPole(nil)
	if err != nil {
		log.Fatal(err)
	}
	sum, err := eval.Run(ctx, e, res.Policy(), eval.Config{Episodes: 100, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("ARS after %d updates and %d steps: greedy mean return %.1f over 100 episodes (the maximum is 500)\n",
		*iterations, res.Steps, sum.MeanReturn)
}
