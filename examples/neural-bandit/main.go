// Command neural-bandit plays a bandit whose candidates are described by
// features and whose reward is a bump in feature space, with the neural-linear
// model and with NeuralUCB, and prints the share of the oracle's reward each
// earns, over all rounds and over the last 500.
package main

import (
	"fmt"
	"log"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/bandit"
)

// reward is a bump around c: no linear model of the features can fit it.
func reward(x []float64) float64 {
	c := [3]float64{0.5, -0.3, 0.2}
	d := 0.0
	for i, v := range x {
		d += (v - c[i]) * (v - c[i])
	}
	return math.Exp(-2 * d)
}

func play(l bandit.FeatureLearner, rounds int) (all, last float64) {
	rng := rand.New(rand.NewPCG(1, 41))
	var got, best, gotLast, bestLast float64
	for i := range rounds {
		fs := make([][]float64, 10)
		for a := range fs {
			fs[a] = []float64{2*rng.Float64() - 1, 2*rng.Float64() - 1, 2*rng.Float64() - 1}
		}
		c, err := l.Act(fs)
		if err != nil {
			log.Fatal(err)
		}
		r := reward(fs[c.Action])
		if err := l.Update(fs[c.Action], r+0.1*rng.NormFloat64()); err != nil {
			log.Fatal(err)
		}
		m := 0.0
		for _, f := range fs {
			m = math.Max(m, reward(f))
		}
		got, best = got+r, best+m
		if i >= rounds-500 {
			gotLast, bestLast = gotLast+r, bestLast+m
		}
	}
	return got / best, gotLast / bestLast
}

func main() {
	cfg := bandit.NeuralConfig{Dim: 3, Alpha: 0.1, Seed: 1}
	linear, err := bandit.NewNeuralLinear(cfg)
	if err != nil {
		log.Fatal(err)
	}
	ucb, err := bandit.NewNeuralUCB(cfg)
	if err != nil {
		log.Fatal(err)
	}
	for _, l := range []struct {
		name string
		l    bandit.FeatureLearner
	}{{"neural-linear", linear}, {"NeuralUCB", ucb}} {
		all, last := play(l.l, 3000)
		fmt.Printf("%-13s share of the oracle's reward: %.3f over 3,000 rounds, %.3f over the last 500\n", l.name, all, last)
	}
}
