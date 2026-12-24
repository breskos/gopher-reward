// Command td3 trains TD3 on the pendulum, where the torque is continuous, and
// evaluates the deterministic policy. Random play scores about −1200 per
// episode; the policy reaches the top of the pendulum and keeps it there.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/td3"
)

func main() {
	steps := flag.Int("steps", 15000, "environment steps to train for")
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	e, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	res, err := td3.Train(ctx, e, td3.Config{TotalSteps: *steps, Warmup: 1000, Seed: *seed})
	if err != nil {
		log.Fatal(err)
	}
	ev, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	sum, err := eval.Run(ctx, ev, td3.Deterministic(res), eval.Config{Episodes: 20, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("TD3 after %d steps: deterministic policy, 20 episodes: mean return %.1f (random play is about -1200)\n", res.Steps, sum.MeanReturn)
}
