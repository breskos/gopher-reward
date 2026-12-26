// Package lagrange sets the Lagrange multiplier of a cost constraint from the
// costs of finished episodes. It is shared by the constrained learners in pg and
// sac.
//
// The multiplier is the output of a PID controller on the excess cost, cost −
// limit. The integral term is plain dual ascent: with the proportional and the
// derivative gains at zero the multiplier moves by KI·(cost − limit) after each
// cost and stays at zero or more, which is the classic Lagrangian update. The
// proportional term reacts to the current excess at once, so the multiplier does
// not have to integrate a large value before the cost falls, and it falls back as
// soon as the cost is below the limit; this damps the overshoot and the
// oscillation of plain dual ascent. The derivative term reacts to a rising cost
// only. The proportional and derivative terms read an exponential average of the
// cost, because the cost of one episode is noisy.
package lagrange

import (
	"fmt"
	"math"
)

// Controller holds the limit and the gains. The zero gains of KP and KD and a
// zero Smoothing give plain dual ascent with step KI.
type Controller struct {
	// Limit is the largest cost per episode the policy should keep.
	Limit float64
	// KI is the integral gain: the step of plain dual ascent.
	KI float64
	// KP is the proportional gain on the averaged excess cost.
	KP float64
	// KD is the derivative gain on a rise of the averaged cost.
	KD float64
	// Smoothing is the weight of the old average in the exponential average of
	// the cost, in [0, 1). Zero uses the last cost as it is.
	Smoothing float64
}

// Validate reports whether the limit and the gains can be used. prefix names
// the caller's type in the error, for example "pg: Constraint".
func (c Controller) Validate(prefix string) error {
	if c.Limit < 0 || math.IsNaN(c.Limit) || math.IsInf(c.Limit, 0) {
		return fmt.Errorf("%s.Limit must be finite and zero or more, got %v", prefix, c.Limit)
	}
	for _, g := range []struct {
		name string
		v    float64
	}{{"LearningRate", c.KI}, {"KP", c.KP}, {"KD", c.KD}} {
		if g.v < 0 || math.IsNaN(g.v) || math.IsInf(g.v, 0) {
			return fmt.Errorf("%s.%s must be finite and zero or more, got %v", prefix, g.name, g.v)
		}
	}
	if !(c.KI > 0 || c.KP > 0) {
		return fmt.Errorf("%s needs a positive LearningRate or KP, or the multiplier never moves", prefix)
	}
	if !(c.Smoothing >= 0 && c.Smoothing < 1) {
		return fmt.Errorf("%s.Smoothing must be in [0, 1), got %v", prefix, c.Smoothing)
	}
	return nil
}

// State is the memory of the controller. Its zero value is the state before the
// first cost; it is saved in checkpoints.
type State struct {
	// Integral is the integral term, kept at zero or more.
	Integral float64 `json:"integral"`
	// Average is the exponential average of the costs seen so far.
	Average float64 `json:"average"`
	// Started reports whether a cost has been seen.
	Started bool `json:"started"`
	// Lambda is the multiplier after the last cost.
	Lambda float64 `json:"lambda"`
}

// FromLambda returns the state of a run that only knows its multiplier, such as
// a checkpoint written before the controller had more state: the multiplier
// becomes the integral term.
func FromLambda(lambda float64) State {
	return State{Integral: lambda, Lambda: lambda}
}

// Step takes the cost of one finished episode (or the mean cost of a rollout)
// and returns the new state. The multiplier is at zero or more.
func (c Controller) Step(s State, cost float64) State {
	excess := cost - c.Limit
	s.Integral = math.Max(0, s.Integral+c.KI*excess)
	prev := s.Average
	if !s.Started {
		s.Average, prev, s.Started = cost, cost, true
	} else {
		s.Average = c.Smoothing*s.Average + (1-c.Smoothing)*cost
	}
	rise := math.Max(0, s.Average-prev)
	s.Lambda = math.Max(0, c.KP*(s.Average-c.Limit)+s.Integral+c.KD*rise)
	return s
}

// Check reports whether a restored state is usable: finite values and no
// negative multiplier or integral.
func (s State) Check(prefix string) error {
	for _, v := range []float64{s.Integral, s.Average, s.Lambda} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%s: the multiplier state holds %v", prefix, v)
		}
	}
	if s.Integral < 0 || s.Lambda < 0 {
		return fmt.Errorf("%s: the multiplier state is negative (integral %v, multiplier %v)", prefix, s.Integral, s.Lambda)
	}
	return nil
}
