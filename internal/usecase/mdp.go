// Package usecase holds the simulators of the use cases in gopher-reward-data
// and the experiments that run on them. Every simulator has a known truth: an
// exact solution for the finite Markov decision processes (this file), a
// closed form or a fine grid for the bandits and the logged policies.
package usecase

import (
	"errors"
	"fmt"
	"math"
)

// Outcome is one possible next state of a transition, with its probability.
type Outcome struct {
	Next int
	Prob float64
}

// Model gives the expected immediate reward of action a in state s and the
// distribution of the next state. The probabilities of the outcomes sum to one.
type Model func(s, a int) (reward float64, outs []Outcome)

// Solve computes the optimal discounted values and a greedy optimal policy of a
// finite MDP by value iteration. It stops when no value changes by more than
// 1e-10, which for discounts up to 0.99 takes a few thousand sweeps at most.
func Solve(states, actions int, model Model, gamma float64) (values []float64, policy []int, err error) {
	if err := checkMDP(states, actions, gamma); err != nil {
		return nil, nil, err
	}
	v := make([]float64, states)
	for sweep := 0; sweep < 100_000; sweep++ {
		delta := 0.0
		for s := range states {
			best := math.Inf(-1)
			for a := range actions {
				if q := qValue(s, a, model, gamma, v); q > best {
					best = q
				}
			}
			delta = math.Max(delta, math.Abs(best-v[s]))
			v[s] = best
		}
		if delta < 1e-10 {
			break
		}
	}
	policy = make([]int, states)
	for s := range states {
		best := math.Inf(-1)
		for a := range actions {
			if q := qValue(s, a, model, gamma, v); q > best {
				best, policy[s] = q, a
			}
		}
	}
	return v, policy, nil
}

// EvaluatePolicy returns the discounted value of every state under a fixed
// policy, by iterating its Bellman equation until no value changes by more than 1e-10.
func EvaluatePolicy(states int, model Model, gamma float64, policy []int) ([]float64, error) {
	if len(policy) != states {
		return nil, fmt.Errorf("usecase: policy has %d entries for %d states; give one action per state", len(policy), states)
	}
	if err := checkMDP(states, 1, gamma); err != nil {
		return nil, err
	}
	v := make([]float64, states)
	for sweep := 0; sweep < 100_000; sweep++ {
		delta := 0.0
		for s := range states {
			q := qValue(s, policy[s], model, gamma, v)
			delta = math.Max(delta, math.Abs(q-v[s]))
			v[s] = q
		}
		if delta < 1e-10 {
			break
		}
	}
	return v, nil
}

func qValue(s, a int, model Model, gamma float64, v []float64) float64 {
	r, outs := model(s, a)
	q := r
	for _, o := range outs {
		q += gamma * o.Prob * v[o.Next]
	}
	return q
}

func checkMDP(states, actions int, gamma float64) error {
	if states < 1 || actions < 1 {
		return errors.New("usecase: an MDP needs states and actions; give at least one of each")
	}
	if !(gamma > 0 && gamma < 1) {
		return fmt.Errorf("usecase: discount must be in (0, 1), got %v", gamma)
	}
	return nil
}
