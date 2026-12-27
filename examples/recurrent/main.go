// Command recurrent trains recurrent policies on a memory task: a cue is shown
// once and must be answered after a delay, so the policy has to remember it.
// It compares a GRU and an LSTM trained with recurrent PPO against the exact
// value of a random answer.
//
//	go run ./examples/recurrent -delay 30 -steps 400000
package main

import (
	"context"
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/recurrent"
)

func main() {
	delay := flag.Int("delay", 30, "steps between the cue and the answer")
	steps := flag.Int("steps", 400000, "environment steps of training per cell")
	seed := flag.Uint64("seed", 1, "seed of the training")
	episodes := flag.Int("episodes", 500, "greedy episodes of the test")
	flag.Parse()

	fmt.Printf("delayed cue, delay %d: a random answer scores 0.5, the best answer 1.0\n", *delay)
	for _, cell := range []string{"gru", "lstm"} {
		e, err := envs.NewDelayedCue(*delay, nil)
		if err != nil {
			log.Fatal(err)
		}
		res, err := recurrent.Train(context.Background(), e, recurrent.Config{
			TotalSteps: *steps, Cell: cell, Seed: *seed,
		})
		if err != nil {
			log.Fatal(err)
		}
		test, err := envs.NewDelayedCue(*delay, nil)
		if err != nil {
			log.Fatal(err)
		}
		sum, err := eval.RunStateful(context.Background(), test, res.Policy(), eval.Config{Episodes: *episodes, Seed: 77})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%-4s after %d steps: greedy accuracy %.3f over %d episodes\n", cell, res.Steps, sum.MeanReturn, *episodes)
	}
}
