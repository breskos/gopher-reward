// Command maintenance learns when to service a machine whose failure risk grows
// with wear, and compares it with the exact optimum from dynamic programming.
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

	m := usecase.DefaultMaintenance()
	fmt.Printf("Wear 0 to %d. Running earns %.0f minus %.2f per wear level; the failure risk grows from %.2f to %.2f,\n",
		m.Max, m.Profit, m.Wear, m.BaseFail, m.BaseFail+m.WearFail)
	fmt.Printf("a failure costs %.0f, a service costs %.0f and resets the wear. Discount %.2f.\n\n",
		m.FailCost, m.ServiceCost, m.Gamma)

	rep, err := usecase.RunMaintenance(*seed, *steps, *episodes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Discounted return from a new machine (higher is better):\n")
	fmt.Printf("  optimal, exact by dynamic programming  %8.2f\n", rep.Optimal)
	fmt.Printf("  learned (DQN), by simulation           %8.2f  ± %.2f\n", rep.Learned.Mean, 2*rep.Learned.StdErr)
	fmt.Printf("  best threshold: service at wear %2d     %8.2f  ± %.2f   (exact %.2f)\n",
		rep.BaselineK, rep.Baseline.Mean, 2*rep.Baseline.StdErr, rep.BaselineExact)
	fmt.Printf("  random action                          %8.2f  ± %.2f\n", rep.Random.Mean, 2*rep.Random.StdErr)
}
