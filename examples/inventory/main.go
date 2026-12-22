// Command inventory learns how many units to order each period, with demand
// that is random, and compares it with the exact optimum, which dynamic
// programming gives for this model.
package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/internal/usecase"
)

func main() {
	seed := flag.Uint64("seed", 1, "seed of the run")
	steps := flag.Int("steps", 60000, "training steps")
	episodes := flag.Int("episodes", 2000, "episodes of each evaluation")
	flag.Parse()

	in := usecase.DefaultInventory()
	fmt.Printf("Stock up to %d, orders up to %d per period, demand %.0f per period on average.\n",
		in.Max, in.MaxOrder, in.Demand)
	fmt.Printf("Costs: %.0f per unit ordered, %.0f per unit held, %.0f per unit short. Discount %.2f.\n\n",
		in.OrderCost, in.HoldCost, in.ShortCost, in.Gamma)

	rep, err := usecase.RunInventory(*seed, *steps, *episodes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Discounted cost from stock %d (the return is negative; higher is better):\n", rep.Start)
	fmt.Printf("  optimal, exact by dynamic programming  %9.2f\n", rep.Optimal)
	fmt.Printf("  learned (DQN), by simulation           %9.2f  ± %.2f\n", rep.Learned.Mean, 2*rep.Learned.StdErr)
	fmt.Printf("  best base-stock order-up-to %2d         %9.2f  ± %.2f   (exact %.2f)\n",
		rep.BaselineK, rep.Baseline.Mean, 2*rep.Baseline.StdErr, rep.BaselineExact)
	fmt.Printf("  random order                           %9.2f  ± %.2f\n", rep.Random.Mean, 2*rep.Random.StdErr)
	fmt.Printf("\nLearned policy is %.1f %% below the optimum.\n", 100*(rep.Optimal-rep.Learned.Mean)/rep.Optimal)
}
