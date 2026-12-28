// Command crossq trains CrossQ with batch normalization of the critics, as in
// the paper, and SAC on the pendulum, and prints how many environment steps
// each needs until the mean of five training episodes reaches −200.
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/sac"
)

// stepsTo returns the steps until the mean of five training episodes of 200
// steps reaches the threshold, or −1.
func stepsTo(returns []float64, threshold float64) int {
	for k := 4; k < len(returns); k++ {
		m := 0.0
		for _, r := range returns[k-4 : k+1] {
			m += r
		}
		if m/5 >= threshold {
			return 200 * (k + 1)
		}
	}
	return -1
}

func main() {
	bn := nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100_000} // the paper's batch renormalization
	for _, run := range []struct {
		name string
		cfg  sac.Config
	}{
		{"SAC", sac.Config{}},
		{"CrossQ, batch norm", sac.Config{CrossQ: true, Beta1: 0.5, Hidden: []int{256, 256}, BatchNorm: &bn}},
	} {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			log.Fatal(err)
		}
		cfg := run.cfg
		cfg.TotalSteps, cfg.Seed = 6_000, 1
		res, err := sac.Train(context.Background(), e, cfg)
		if err != nil {
			log.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), e, res.Policy(), eval.Config{Episodes: 20, Seed: 1001})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%-18s steps to -200: %5d; after 6,000 steps the deterministic policy returns %.1f over 20 episodes\n",
			run.name, stepsTo(res.Returns, -200), sum.MeanReturn)
	}
}
