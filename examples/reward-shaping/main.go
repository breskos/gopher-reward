// Command reward-shaping shows how reward functions are built from named,
// tested parts and how potential-based shaping changes the reward without
// changing which action is best.
//
// The environment is a chain of states where the goal pays only at the end.
// The reward is a weighted sum of a goal bonus, a cost for every step and a
// penalty for moving left, and it is shaped with the distance to the goal.
package main

import (
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/envs"
)

const (
	states = 6
	gamma  = 0.95
)

func main() {
	goal := reward.Func(func(c reward.Context) float64 {
		if c.Done && c.NextState[0] == states-1 {
			return 1
		}
		return 0
	})
	stepCost := reward.Func(func(reward.Context) float64 { return -0.01 })
	leftPenalty, err := reward.NewForbid(func(c reward.Context) bool { return c.Action[0] == 0 }, 0.05)
	if err != nil {
		log.Fatal(err)
	}
	sum, err := reward.NewSum(
		reward.Term{Name: "goal", Weight: 10, Reward: goal},
		reward.Term{Name: "step", Weight: 1, Reward: stepCost},
		reward.Term{Name: "left", Weight: 1, Reward: leftPenalty},
	)
	if err != nil {
		log.Fatal(err)
	}

	distance := func(s []float64) float64 { return s[0] / (states - 1) }
	shaped, err := reward.NewShaping(sum, distance, gamma)
	if err != nil {
		log.Fatal(err)
	}
	clipped, err := reward.NewClip(shaped, -2, 2)
	if err != nil {
		log.Fatal(err)
	}

	// The terms of the first two steps of the best policy, moving right.
	c := reward.Context{State: []float64{0}, Action: []float64{1}, NextState: []float64{1}}
	total, parts := sum.Breakdown(c)
	fmt.Printf("step 0 -> 1 (right), terms %v, total %.2f\n", parts, total)
	fmt.Printf("  shaped and clipped: %.3f\n", clipped.Score(c))

	c = reward.Context{State: []float64{1}, Action: []float64{0}, NextState: []float64{0}}
	total, parts = sum.Breakdown(c)
	fmt.Printf("step 1 -> 0 (left), terms %v, total %.2f\n", parts, total)
	fmt.Printf("  shaped and clipped: %.3f\n", clipped.Score(c))

	// Run the best policy on the chain to see the full reward of an episode.
	chain, err := envs.NewChain(states, clipped)
	if err != nil {
		log.Fatal(err)
	}
	if _, err := chain.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		log.Fatal(err)
	}
	total = 0
	for n := 0; ; n++ {
		st, err := chain.Step([]float64{1})
		if err != nil {
			log.Fatal(err)
		}
		total += st.Reward
		if st.Done() {
			fmt.Printf("best policy reaches the goal in %d steps, shaped return %.3f\n", n+1, total)
			break
		}
	}
}
