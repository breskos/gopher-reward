// Command offline learns policies from a log of random cart-pole play, without
// any environment steps: behaviour cloning, which copies the random policy, and
// the conservative Q-learning (CQL) and implicit Q-learning (IQL) learners. The
// log is 200 episodes long; the evaluation runs each policy in the environment.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/offline"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// randomLog plays uniformly random actions and records every step.
func randomLog(episodes int, seed uint64) ([]transition.Transition, error) {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []transition.Transition
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			return nil, err
		}
		for {
			a := rng.IntN(2)
			st, err := e.Step([]float64{float64(a)})
			if err != nil {
				return nil, err
			}
			out = append(out, transition.Transition{
				State: obs, Action: []float64{float64(a)}, Reward: st.Reward,
				NextState: st.Observation, Done: st.Terminated, Probability: 0.5,
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return out, nil
}

func main() {
	seed := flag.Uint64("seed", 1, "seed of the log and the learners")
	episodes := flag.Int("episodes", 200, "episodes of random play in the log")
	flag.Parse()

	ctx := context.Background()
	data, err := randomLog(*episodes, *seed)
	if err != nil {
		log.Fatal(err)
	}
	score := func(pol func([]float64) []float64) float64 {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			log.Fatal(err)
		}
		sum, err := eval.Run(ctx, e, pol, eval.Config{Episodes: 50, Seed: *seed + 1000})
		if err != nil {
			log.Fatal(err)
		}
		return sum.MeanReturn
	}

	sp, err := space.NewDiscrete(2)
	if err != nil {
		log.Fatal(err)
	}
	bc, err := offline.BehaviourCloning(ctx, data, sp, offline.BCConfig{TotalSteps: 4000, Seed: *seed})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("log: %d steps from %d episodes of random play (the random level is about 22)\n", len(data), *episodes)
	fmt.Printf("behaviour cloning, 50 episodes: mean return %.1f\n", score(func(o []float64) []float64 {
		a, _ := bc.Act(o)
		return a
	}))
	for _, alg := range []string{offline.CQL, offline.IQL} {
		res, err := offline.TrainDiscrete(ctx, data, 2, offline.DiscreteConfig{Algorithm: alg, TotalSteps: 20000, Seed: *seed})
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%s after %d gradient steps, 50 episodes: mean return %.1f\n", alg, res.Steps, score(res.Policy()))
	}
}
