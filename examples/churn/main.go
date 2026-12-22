// Command churn judges retention offers on logged decisions. A service offered
// nothing, 10 % or 20 % discounts to customers who might leave. The logged
// decisions were made by an earlier policy, so the value of a new policy is
// estimated from the log, and the estimates are compared with the true values.
package main

import (
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"sort"

	"github.com/breskos/gopher-reward/internal/usecase"
)

func main() {
	seed := flag.Uint64("seed", 1, "seed of the run")
	n := flag.Int("logged", 5000, "logged decisions")
	targeted := flag.Bool("targeted", false, "use the targeted logger, which hides most offers from most customers")
	flag.Parse()

	c := usecase.DefaultChurn()
	logger, name := usecase.Randomized, "randomized (uniform over three offers)"
	if *targeted {
		logger, name = usecase.Targeted, "targeted (nothing above tenure 0.5, 20 % below)"
	}
	fmt.Printf("Logging policy: %s, %d customers.\n\n", name, *n)
	rng := rand.New(rand.NewPCG(*seed, 1))
	data := c.Logged(rng, *n, logger)
	trials, err := usecase.EvaluateChurn(data, *seed)
	if err != nil {
		log.Fatal(err)
	}
	sort.SliceStable(trials, func(i, j int) bool { return trials[i].Policy < trials[j].Policy })
	fmt.Printf("  %-42s %-6s %8s %8s %-18s %s\n", "policy", "method", "truth", "estimate", "95 % interval", "covers")
	for _, t := range trials {
		truth := c.Truth(usecase.ChurnPolicies()[t.Policy])
		covers := "no"
		if truth >= t.Low && truth <= t.Up {
			covers = "yes"
		}
		fmt.Printf("  %-42s %-6s %8.3f %8.3f [%7.3f, %7.3f] %s\n", t.Policy, t.Estimate, truth, t.Value, t.Low, t.Up, covers)
	}
}
