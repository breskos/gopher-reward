package dqn

import (
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/mask"
)

// MaskedGreedy is Greedy restricted to the allowed actions of mask. It is the
// policy to evaluate after training with Config.ActionMask.
func MaskedGreedy(q *nn.Network, allowed func(obs []float64) []bool) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		qs, err := q.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		m := allowed(obs)
		if mask.Check(m, len(qs)) != nil {
			return []float64{0}
		}
		return []float64{float64(mask.Greedy(qs, m))}
	}
}
