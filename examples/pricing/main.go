// Command pricing sets prices for customers of two segments. It compares three
// learners that learn online, then judges candidate prices on a log of an
// earlier pricing policy without running them.
package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/internal/usecase"
)

func main() {
	seed := flag.Uint64("seed", 1, "seed of the run")
	rounds := flag.Int("rounds", 20000, "customers of the online part")
	logged := flag.Int("logged", 20000, "logged customers of the offline part")
	flag.Parse()
	p := usecase.DefaultPricing()

	fmt.Printf("Prices %v. The best price is %v for segment 0 and %v for segment 1.\n",
		p.Prices, p.Prices[p.BestArm(0)], p.Prices[p.BestArm(1)])
	fmt.Printf("Expected profit per customer with the best prices: %.3f\n\n", p.OptimalValue())

	fmt.Println("Online: expected regret per customer against the best price of each segment (0 is perfect).")
	learners, err := usecase.RunPricing(*seed, *rounds)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("  %-15s %8s %12s\n", "learner", "all", "last 10 %")
	for _, r := range learners {
		fmt.Printf("  %-15s %8.4f %12.4f\n", r.Name, r.Regret, r.LastRegret)
	}

	fmt.Println()
	fmt.Println("Offline: candidate prices judged on a log of the logging policy, without running them.")
	data := p.LogPricing(*seed, *logged)
	trials, err := p.EvaluatePricing(data, *seed)
	if err != nil {
		log.Fatal(err)
	}
	printTrials(trials)
}

func printTrials(trials []usecase.PricingTrial) {
	fmt.Printf("  %-34s %-6s %8s %8s %-18s %s\n", "candidate", "method", "truth", "estimate", "95 % interval", "covers")
	for _, t := range trials {
		covers := "no"
		if t.Truth >= t.Low && t.Truth <= t.Up {
			covers = "yes"
		}
		fmt.Printf("  %-34s %-6s %8.3f %8.3f [%7.3f, %7.3f] %s\n", t.Name, t.Estimate, t.Truth, t.Value, t.Low, t.Up, covers)
	}
}
