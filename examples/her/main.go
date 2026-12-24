// Command her trains TD3 on the point-goal environment, where a sparse reward
// gives no signal unless the goal is reached, with and without the hindsight
// experience replay hook, and reports the success rate of each.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/her"
	"github.com/breskos/gopher-reward/td3"
)

func main() {
	steps := flag.Int("steps", 20000, "environment steps per run")
	seed := flag.Uint64("seed", 11, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	for _, k := range []int{0, 4} {
		e, err := envs.NewPointGoal()
		if err != nil {
			log.Fatal(err)
		}
		cfg := td3.Config{TotalSteps: *steps, Seed: *seed}
		if k > 0 {
			cfg.Relabel, err = her.Hook(e, k, *seed)
			if err != nil {
				log.Fatal(err)
			}
		}
		res, err := td3.Train(ctx, e, cfg)
		if err != nil {
			log.Fatal(err)
		}
		ev, err := envs.NewPointGoal()
		if err != nil {
			log.Fatal(err)
		}
		rate, err := her.Success(ctx, ev, td3.Deterministic(res), 200, *seed+1000)
		if err != nil {
			log.Fatal(err)
		}
		name := "without HER"
		if k > 0 {
			name = fmt.Sprintf("with HER, %d goals per step", k)
		}
		fmt.Printf("TD3 %-26s after %d steps: success %.2f over 200 episodes\n", name, res.Steps, rate)
	}
}
