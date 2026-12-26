package sac

import (
	"errors"
	"fmt"
	"math"
)

// Constraint asks the policy to keep the cost of an episode at or below Limit,
// as well as to maximize the return. It is the soft actor-critic form of a
// Lagrangian constraint: a second critic predicts the cost-to-go, the actor
// minimizes the reward objective plus λ times the cost, and the multiplier λ
// rises while the episodes cost more than Limit and falls back to zero when they
// cost less (dual ascent, one step per finished episode).
//
// The environment must report the cost of each step, for example with env.WithCost.
// A constrained run uses one cost critic with a target and does not support
// quantile critics or CrossQ; both are refused with an error.
type Constraint struct {
	// Limit is the largest mean cost per episode the policy should keep; zero or more.
	Limit float64
	// LearningRate is the step size of the multiplier. Default 0.01.
	LearningRate float64
}

// withDefaults fills in the defaults and checks the values.
func (c Constraint) withDefaults() (Constraint, error) {
	if c.Limit < 0 || math.IsNaN(c.Limit) || math.IsInf(c.Limit, 0) {
		return c, fmt.Errorf("sac: Constraint.Limit must be finite and zero or more, got %v", c.Limit)
	}
	if c.LearningRate == 0 {
		c.LearningRate = 0.01
	}
	if c.LearningRate < 0 || math.IsNaN(c.LearningRate) || math.IsInf(c.LearningRate, 0) {
		return c, fmt.Errorf("sac: Constraint.LearningRate must be positive, got %v", c.LearningRate)
	}
	return c, nil
}

// dualStep moves the multiplier by the episode's excess cost and keeps it at zero
// or more.
func dualStep(lambda, episodeCost float64, c Constraint) float64 {
	return math.Max(0, lambda+c.LearningRate*(episodeCost-c.Limit))
}

// errNoCostReport is returned when a constrained run gets an environment without
// per-step costs.
var errNoCostReport = errors.New("sac: a constrained run needs an environment that reports the cost of each step, such as env.WithCost")
