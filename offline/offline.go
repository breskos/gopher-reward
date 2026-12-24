// Package offline learns from logged transitions only: no environment is used
// while learning. Behaviour cloning copies the policy that produced the log;
// conservative Q-learning (CQL, Kumar et al., 2020), implicit Q-learning (IQL,
// Kostrikov et al., 2022) and batch-constrained Q-learning (BCQ, Fujimoto et al.,
// 2019) learn values from the log for discrete actions. The continuous algorithms
// (TD3+BC, a conservative critic) are in package td3.
//
// Learned policies should be judged before they act: the off-policy estimators of
// package ope and the guardrail of package agent read the same kind of log.
//
// A run is a pure function of its seed.
package offline

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/transition"
)

// checkDiscrete verifies a log of discrete actions with n actions and returns the
// state length.
func checkDiscrete(data []transition.Transition, n int) (int, error) {
	if len(data) == 0 {
		return 0, errors.New("offline: the log is empty; pass at least one logged transition")
	}
	if n < 2 {
		return 0, fmt.Errorf("offline: need at least two actions, got %d; with one action there is nothing to choose", n)
	}
	d := len(data[0].State)
	for i, t := range data {
		if len(t.State) != d || len(t.NextState) != d {
			return 0, fmt.Errorf("offline: transition %d has a state of length %d, want %d; every transition must have the same observation size", i, len(t.State), d)
		}
		if len(t.Action) != 1 {
			return 0, fmt.Errorf("offline: transition %d needs one action, the index of the action taken", i)
		}
		if a := int(t.Action[0]); float64(a) != t.Action[0] || a < 0 || a >= n {
			return 0, fmt.Errorf("offline: transition %d has action %v, want an integer in [0, %d); the action indices must match the number of actions", i, t.Action[0], n)
		}
	}
	return d, nil
}

// batch returns size indices drawn uniformly from n transitions.
func batch(rng *rand.Rand, n, size int) []int {
	idx := make([]int, size)
	for i := range idx {
		idx[i] = rng.IntN(n)
	}
	return idx
}

// argmax returns the index of the largest value, the first on ties.
func argmax(v []float64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// softmax returns the probabilities of the logits z.
func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = max(m, v)
	}
	p := make([]float64, len(z))
	var sum float64
	for i, v := range z {
		p[i] = math.Exp(v - m)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

func defaultInt(v *int, d int) {
	if *v == 0 {
		*v = d
	}
}

func defaultFloat(v *float64, d float64) {
	if *v == 0 {
		*v = d
	}
}
