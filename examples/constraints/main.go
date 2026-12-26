// Command constraints trains PPO on cart-pole with a cost: the distance of the
// cart from the centre, per step. One policy learns without a limit and one
// with a limit of 10 on the mean cost per episode. Both balance the pole; the
// constrained one also stays near the middle.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/pg"
)

// centred is cart-pole with the cost |x| per step.
func centred() env.Env {
	c, err := envs.NewCartPole(nil)
	if err != nil {
		log.Fatal(err)
	}
	e, err := env.WithCost(c, func(obs []float64) float64 { return math.Abs(obs[0]) })
	if err != nil {
		log.Fatal(err)
	}
	return e
}

// evaluate runs the policy for n episodes and returns the mean return and the
// mean cost per episode.
func evaluate(pol func([]float64) []float64, n int, seed uint64) (ret, cost float64) {
	e := centred()
	costs := e.(env.CostReporter)
	rng := rand.New(rand.NewPCG(seed, 1))
	for range n {
		obs, err := e.Reset(rng)
		if err != nil {
			log.Fatal(err)
		}
		for {
			st, err := e.Step(pol(obs))
			if err != nil {
				log.Fatal(err)
			}
			ret += st.Reward
			cost += costs.LastCost()
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return ret / float64(n), cost / float64(n)
}

func main() {
	steps := flag.Int("steps", 150_000, "environment steps to train for")
	seed := flag.Uint64("seed", 1, "seed of the run")
	limit := flag.Float64("limit", 10, "largest mean cost per episode")
	flag.Parse()

	for _, run := range []struct {
		name       string
		constraint *pg.Constraint
	}{
		{"without a limit", nil},
		{fmt.Sprintf("with the limit %g", *limit), &pg.Constraint{Limit: *limit, LearningRate: 0.01, KP: 0.5, Smoothing: 0.9}},
	} {
		res, err := pg.Train(context.Background(), centred(), pg.Config{
			Method: pg.PPO, TotalSteps: *steps, Seed: *seed, Constraint: run.constraint,
		}, nil)
		if err != nil {
			log.Fatal(err)
		}
		ret, cost := evaluate(pg.Greedy(res.Actor), 50, *seed+1000)
		fmt.Printf("%-18s greedy policy, 50 episodes: return %.1f, cost %.1f per episode, multiplier %.3f\n", run.name+":", ret, cost, res.Lambda)
	}
}
