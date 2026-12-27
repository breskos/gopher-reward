package ope

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

// weights of four actions over three features. The best action depends on the
// context, so the policies differ.
var weights = [][]float64{
	{1.0, 0.0, 0.2},
	{0.0, 1.0, -0.2},
	{-0.5, -0.5, 0.6},
	{0.4, 0.4, 0.0},
}

const numActions = 4

func expectedReward(x []float64, a int) float64 {
	v := 0.0
	for i := range x {
		v += weights[a][i] * x[i]
	}
	return v
}

// bestOf returns the action with the highest expected reward in x.
func bestOf(x []float64) int {
	best := 0
	for a := range numActions {
		if expectedReward(x, a) > expectedReward(x, best) {
			best = a
		}
	}
	return best
}

// logger is the logging policy: it plays the best action with probability
// 1-eps and any action with probability eps/K.
func logger(eps float64) Probabilities {
	return func(x []float64) []float64 {
		p := make([]float64, numActions)
		for a := range p {
			p[a] = eps / numActions
		}
		p[bestOf(x)] += 1 - eps
		return p
	}
}

// target policies to evaluate.
func bestPolicy(x []float64) []float64 {
	p := make([]float64, numActions)
	p[bestOf(x)] = 1
	return p
}

func worstPolicy(x []float64) []float64 {
	worst := 0
	for a := range numActions {
		if expectedReward(x, a) < expectedReward(x, worst) {
			worst = a
		}
	}
	p := make([]float64, numActions)
	p[worst] = 1
	return p
}

func uniformPolicy([]float64) []float64 {
	p := make([]float64, numActions)
	for a := range p {
		p[a] = 1.0 / numActions
	}
	return p
}

// collect logs n steps of the logging policy on a contextual bandit with noise.
func collect(t *testing.T, n int, eps float64, noise float64, seed uint64) []transition.Transition {
	t.Helper()
	env, err := envs.NewContextualBandit(weights, noise, nil)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 17))
	mu := logger(eps)
	var data []transition.Transition
	for range n {
		obs, err := env.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		p := mu(obs)
		a := sampleIndex(rng, p)
		st, err := env.Step([]float64{float64(a)})
		if err != nil {
			t.Fatal(err)
		}
		data = append(data, transition.Transition{
			State:       obs,
			Action:      []float64{float64(a)},
			Reward:      st.Reward,
			NextState:   st.Observation,
			Done:        true,
			Probability: p[a],
		})
	}
	return data
}

func sampleIndex(rng *rand.Rand, p []float64) int {
	u := rng.Float64()
	acc := 0.0
	for a, v := range p {
		acc += v
		if u < acc {
			return a
		}
	}
	return len(p) - 1
}

// trueValue computes the expected reward per step of a policy by Monte Carlo
// over fresh contexts; the noise of the reward has zero mean.
func trueValue(policy Probabilities) float64 {
	rng := rand.New(rand.NewPCG(1234, 5678))
	const n = 400000
	sum := 0.0
	for range n {
		x := []float64{rng.Float64()*2 - 1, rng.Float64()*2 - 1, rng.Float64()*2 - 1}
		p := policy(x)
		for a := range numActions {
			sum += p[a] * expectedReward(x, a)
		}
	}
	return sum / n
}
