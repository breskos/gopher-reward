// Command dqn trains Double DQN on cart-pole and evaluates the greedy policy.
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

func main() {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		log.Fatal(err)
	}
	res, err := dqn.Train(context.Background(), e, dqn.Config{
		TotalSteps:   80_000,
		Double:       true,
		Tau:          0.01,
		LearningRate: 1e-3,
		Seed:         1,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("training episodes %d, last return %.1f\n", len(res.Returns), res.Returns[len(res.Returns)-1])

	sum, err := eval.Run(context.Background(), e, dqn.Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("greedy policy, 100 episodes: mean return %.1f (the maximum is 500)\n", sum.MeanReturn)
}
