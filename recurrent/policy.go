package recurrent

import (
	"math"

	"github.com/breskos/gopher-reward/eval"
)

// stateful is a recurrent network with the state of the episode in progress,
// in the form eval.RunStateful takes.
type stateful struct {
	net    Policy
	state  State
	action func(y []float64) []float64
}

func (s *stateful) Reset() { s.state = s.net.NewState() }

// Act reads the observation, keeps the new state and returns the action. An
// observation the network cannot take gives a nil action, which eval reports
// as an error of the environment.
func (s *stateful) Act(obs []float64) []float64 {
	if s.state == nil {
		s.Reset()
	}
	y, next, err := s.net.Step(s.state, obs)
	if err != nil {
		return nil
	}
	s.state = next
	return s.action(y)
}

// Policy returns the policy to deploy, with its memory, in the form
// eval.RunStateful takes: the most probable action for discrete actions, the
// mean clipped to [Low, High] for continuous ones. Each call returns a policy
// with its own state.
func (r *Result) Policy() eval.Stateful {
	if r.LogStd == nil {
		return &stateful{net: r.Net, action: greedyAction}
	}
	low, high := r.Low, r.High
	return &stateful{net: r.Net, action: func(mu []float64) []float64 {
		a := make([]float64, len(mu))
		for j := range mu {
			a[j] = math.Max(low[j], math.Min(high[j], mu[j]))
		}
		return a
	}}
}

// Policy returns the policy to deploy, with its memory, in the form
// eval.RunStateful takes: the action with the largest value. Each call returns
// a policy with its own state.
func (r *DQNResult) Policy() eval.Stateful {
	return &stateful{net: r.Net, action: greedyAction}
}

func greedyAction(y []float64) []float64 { return []float64{float64(argmax(y))} }
