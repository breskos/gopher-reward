// Command structured trains two learners on a multi-discrete action: the dials
// environment shows a target setting for each of two dials, and the action sets
// both dials at once. Branching DQN has one block of Q-values per dial; PPO has
// one softmax per dial. Both are scored greedily; the best return is 10.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/pg"
)

func dials() *envs.Dials {
	d, err := envs.NewDials()
	if err != nil {
		log.Fatal(err)
	}
	return d
}

func main() {
	seed := flag.Uint64("seed", 1, "seed of the runs")
	flag.Parse()
	ctx := context.Background()
	sizes := []int{envs.DialsSettings, envs.DialsSettings}

	b, err := dqn.TrainBranching(ctx, dials(), dqn.Config{
		TotalSteps: 20_000, Hidden: []int{64}, BufferSize: 20_000, BatchSize: 64,
		Warmup: 500, TargetEvery: 200, LearningRate: 1e-3, EpsilonSteps: 10_000, Seed: *seed,
	})
	if err != nil {
		log.Fatal(err)
	}
	sum, err := eval.Run(ctx, dials(), dqn.BranchGreedy(b.Q, b.Sizes), eval.Config{Episodes: 50, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("branching DQN, 20,000 steps: greedy return %.2f of 10\n", sum.MeanReturn)

	p, err := pg.Train(ctx, dials(), pg.Config{
		Method: pg.PPO, TotalSteps: 8_000, Rollout: 200, Hidden: []int{32},
		Epochs: 4, MiniBatch: 50, LearningRate: 3e-3, Seed: *seed,
	}, nil)
	if err != nil {
		log.Fatal(err)
	}
	sum, err = eval.Run(ctx, dials(), pg.MultiGreedy(p.Actor, sizes), eval.Config{Episodes: 50, Seed: *seed + 1000})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("PPO, 8,000 steps:            greedy return %.2f of 10\n", sum.MeanReturn)
}
