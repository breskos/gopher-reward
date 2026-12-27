// Command policy-gradient trains a policy on the cart-pole environment with
// PPO and with A2C, and evaluates the greedy policy of each.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/pg"
)

func main() {
	steps := flag.Int("steps", 100000, "environment steps for PPO (A2C gets three times as many)")
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	for _, run := range []struct {
		method pg.Method
		steps  int
	}{
		{pg.PPO, *steps},
		{pg.A2C, 3 * *steps},
	} {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			log.Fatal(err)
		}
		last := pg.Iteration{}
		res, err := pg.Train(ctx, e, pg.Config{
			Method: run.method, TotalSteps: run.steps, Seed: *seed,
			Progress: func(it pg.Iteration) { last = it },
		})
		if err != nil {
			log.Fatal(err)
		}
		sum, err := eval.Run(ctx, e, pg.Greedy(res.Actor), eval.Config{Episodes: 100, Seed: *seed + 1000})
		if err != nil {
			log.Fatal(err)
		}
		training := "no episode finished in the last rollout"
		if !math.IsNaN(last.MeanReturn) {
			training = fmt.Sprintf("training return %.1f in the last rollout", last.MeanReturn)
		}
		fmt.Printf("%-4s after %6d steps: %s; greedy mean return %.1f over 100 episodes\n",
			run.method, res.Steps, training, sum.MeanReturn)
	}
}
