// Command gail imitates an expert on the pendulum. The expert is a TRPO policy
// trained on the pendulum with the reward scaled by 0.1, which the example
// records and then forgets; the imitator learns from the recorded pairs alone,
// with GAIL, and the two returns are compared on the unscaled pendulum.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/gail"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/space"
)

func main() {
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	const steps = 200000
	pd, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	scaled, err := env.ScaleReward(pd, 0.1)
	if err != nil {
		log.Fatal(err)
	}
	expert, err := pg.Train(ctx, scaled, pg.Config{Method: pg.TRPO, TotalSteps: steps, Rollout: 2048, Seed: *seed, Hidden: []int{64, 64}}, nil)
	if err != nil {
		log.Fatal(err)
	}
	demoEnv, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	demos, err := gail.Collect(ctx, demoEnv, pg.Mean(expert.Actor, demoEnv.ActionSpace().(space.Box)), 10, *seed)
	if err != nil {
		log.Fatal(err)
	}

	gEnv, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	imitator, err := gail.Train(ctx, gEnv, demos, gail.Config{
		Policy:             pg.Config{Method: pg.TRPO, TotalSteps: steps, Rollout: 2048, Seed: *seed, Hidden: []int{64, 64}},
		Hidden:             []int{16},
		DiscriminatorRate:  1e-3,
		DiscriminatorSteps: 10,
		Seed:               *seed,
	}, nil)
	if err != nil {
		log.Fatal(err)
	}

	ev, err := envs.NewPendulum(nil)
	if err != nil {
		log.Fatal(err)
	}
	box := ev.ActionSpace().(space.Box)
	expertSum, err := eval.Run(ctx, ev, pg.Mean(expert.Actor, box), eval.Config{Episodes: 20, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	imitatorSum, err := eval.Run(ctx, ev, pg.Mean(imitator.Actor, box), eval.Config{Episodes: 20, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("pendulum, %d expert pairs: expert mean return %.1f, imitator %.1f over 20 episodes (random play is about -1200)\n",
		demos.Len(), expertSum.MeanReturn, imitatorSum.MeanReturn)
}
