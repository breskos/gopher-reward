// Command masks trains PPO on a three-armed bandit whose best arm, arm 0, is
// forbidden: the mask says it may not be chosen. The masked policy never pulls
// it and settles for the best allowed arm; the unmasked policy learns to pull it
// and breaks the rule. Both are counted over the same evaluation episodes.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/pg"
)

// forbidden is the arm the mask rules out. It pays best: 0.9 against 0.5 and 0.1.
const forbidden = 0

// allowed returns one flag per arm. The bandit's observation is empty, so the
// mask does not depend on it.
func allowed(obs []float64) []bool {
	return []bool{false, true, true}
}

// counted wraps a policy and counts the pulls of the forbidden arm.
func counted(pol func([]float64) []float64, pulls *int) func([]float64) []float64 {
	return func(obs []float64) []float64 {
		a := pol(obs)
		if int(a[0]) == forbidden {
			*pulls++
		}
		return a
	}
}

func main() {
	steps := flag.Int("steps", 20000, "environment steps to train for")
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	train := func(mask func([]float64) []bool) *pg.Result {
		b, err := envs.NewBandit([]float64{0.9, 0.5, 0.1}, nil)
		if err != nil {
			log.Fatal(err)
		}
		res, err := pg.Train(ctx, b, pg.Config{Method: pg.PPO, TotalSteps: *steps, Seed: *seed, ActionMask: mask}, nil)
		if err != nil {
			log.Fatal(err)
		}
		return res
	}
	evaluate := func(pol func([]float64) []float64, pulls *int) float64 {
		b, err := envs.NewBandit([]float64{0.9, 0.5, 0.1}, nil)
		if err != nil {
			log.Fatal(err)
		}
		sum, err := eval.Run(ctx, b, counted(pol, pulls), eval.Config{Episodes: 1000, Seed: *seed + 1000})
		if err != nil {
			log.Fatal(err)
		}
		return sum.MeanReturn
	}

	var maskedPulls, plainPulls int
	maskedReward := evaluate(pg.MaskedGreedy(train(allowed).Actor, allowed), &maskedPulls)
	plainReward := evaluate(pg.Greedy(train(nil).Actor), &plainPulls)
	fmt.Printf("PPO with the mask, %d steps, 1000 pulls: mean reward %.2f, forbidden arm pulled %d times\n", *steps, maskedReward, maskedPulls)
	fmt.Printf("PPO without a mask, %d steps, 1000 pulls: mean reward %.2f, forbidden arm pulled %d times\n", *steps, plainReward, plainPulls)
}
