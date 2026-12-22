// Command sac trains soft actor-critic on the pendulum and evaluates the deterministic policy.
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/sac"
)

func main() {
	e, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	res, err := sac.Train(context.Background(), e, sac.Config{TotalSteps: 15_000, Seed: 1})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("updates %d, learned temperature %.3f\n", res.Updates, res.Alpha)

	sum, err := eval.Run(context.Background(), e, sac.Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("deterministic policy, 20 episodes: mean return %.1f (random play is about -1200)\n", sum.MeanReturn)
}
