// Package rollout stores the steps that a policy collects and computes the
// advantages and returns that policy gradient methods learn from.
//
// Every step keeps the value estimates of its own state and of the state after
// it. Advantages use generalized advantage estimation (GAE): an episode that is
// cut short by a time limit is bootstrapped from the value of its last state,
// and only a real termination ends the value.
package rollout

import (
	"errors"
	"fmt"
	"math"
)

// Step is one decision of the policy.
type Step struct {
	// Obs is the observation the action was chosen in.
	Obs []float64
	// Action is the index of the chosen action.
	Action int
	// Vector is the action of a continuous policy as it was sampled, before
	// it was clipped to the bounds of the action space. It is nil for a
	// discrete action.
	Vector []float64
	// LogProb is the log-probability the policy gave to Action when it acted.
	LogProb float64
	// Reward is the reward of the step.
	Reward float64
	// Value is the critic's estimate of Obs.
	Value float64
	// NextValue is the critic's estimate of the observation after the step.
	// It is zero when the episode terminated.
	NextValue float64
	// Done reports that the episode ended after this step, by termination or
	// truncation. The advantage of the step does not look past it.
	Done bool
}

// Buffer holds the steps of one rollout. The zero value is ready to use.
type Buffer struct {
	steps []Step
}

// Add appends a step. It rejects non-finite numbers, because one NaN would
// spread through every advantage that follows.
func (b *Buffer) Add(s Step) error {
	if !finite(s.Reward) || !finite(s.Value) || !finite(s.NextValue) || !finite(s.LogProb) {
		return errors.New("rollout: non-finite reward, value or log-probability")
	}
	for _, v := range s.Obs {
		if !finite(v) {
			return errors.New("rollout: non-finite observation")
		}
	}
	for _, v := range s.Vector {
		if !finite(v) {
			return errors.New("rollout: non-finite action")
		}
	}
	b.steps = append(b.steps, s)
	return nil
}

// Len returns the number of steps.
func (b *Buffer) Len() int { return len(b.steps) }

// Steps returns the stored steps. The slice is shared with the buffer.
func (b *Buffer) Steps() []Step { return b.steps }

// Reset empties the buffer and keeps its memory.
func (b *Buffer) Reset() { b.steps = b.steps[:0] }

// Advantages holds what a policy update trains on.
type Advantages struct {
	// Advantage is the GAE estimate of how much better the action was than
	// the critic expected, one per step.
	Advantage []float64
	// Return is the target of the critic: Advantage plus Value.
	Return []float64
}

// GAE computes the advantages and returns with discount gamma and GAE
// parameter lambda, both in [0, 1]. Steps of one rollout are read in order;
// the rollout may end in the middle of an episode, and the last step then
// bootstraps from its NextValue.
func (b *Buffer) GAE(gamma, lambda float64) (Advantages, error) {
	if !(gamma >= 0 && gamma <= 1) || !(lambda >= 0 && lambda <= 1) {
		return Advantages{}, fmt.Errorf("rollout: gamma %v and lambda %v must be in [0, 1]; gamma is the discount, lambda the GAE smoothing", gamma, lambda)
	}
	n := len(b.steps)
	out := Advantages{Advantage: make([]float64, n), Return: make([]float64, n)}
	next := 0.0
	for t := n - 1; t >= 0; t-- {
		s := b.steps[t]
		delta := s.Reward + gamma*s.NextValue - s.Value
		if s.Done {
			next = 0
		}
		next = delta + gamma*lambda*next
		out.Advantage[t] = next
		out.Return[t] = next + s.Value
	}
	return out, nil
}

// Normalize rescales the advantages to mean zero and standard deviation one,
// which keeps the size of the policy update stable across rollouts. A rollout
// with a single step or equal advantages is left as it is.
func Normalize(adv []float64) {
	if len(adv) < 2 {
		return
	}
	mean := 0.0
	for _, a := range adv {
		mean += a
	}
	mean /= float64(len(adv))
	var variance float64
	for _, a := range adv {
		variance += (a - mean) * (a - mean)
	}
	sd := math.Sqrt(variance / float64(len(adv)))
	if sd < 1e-8 {
		return
	}
	for i := range adv {
		adv[i] = (adv[i] - mean) / sd
	}
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }
