package sac

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/lagrange"
)

// Constraint asks the policy to keep the cost of an episode at or below Limit,
// as well as to maximize the return. It is the soft actor-critic form of a
// Lagrangian constraint: a second critic predicts the cost-to-go, and the actor
// follows the gradient of (Q_reward − λ·Q_cost) / (1 + λ), so the scale of the
// critic term stays the same while λ grows and the entropy term keeps its weight.
//
// The multiplier λ is set after each finished episode by a PID controller on the
// excess cost, episode cost − Limit. With KP and KD at zero (the default) it is
// plain dual ascent: λ moves by LearningRate·(cost − Limit) and stays at zero or
// more. A proportional gain makes λ react to the current excess at once and fall
// back when the cost is below the limit, which damps the overshoot of plain
// dual ascent; KP, KD and Smoothing read an exponential average of the episode
// costs.
//
// The environment must report the cost of each step, for example with env.WithCost.
// A constrained run uses one cost critic with a target and does not support
// quantile critics or CrossQ; both are refused with an error.
type Constraint struct {
	// Limit is the largest mean cost per episode the policy should keep; zero or more.
	Limit float64
	// LearningRate is the integral gain: the step of dual ascent per episode.
	// Default 0.01 when KP is zero as well.
	LearningRate float64
	// KP is the proportional gain on the averaged excess cost. Default 0.
	KP float64
	// KD is the derivative gain on a rise of the averaged cost. Default 0.
	KD float64
	// Smoothing is the weight of the old value in the exponential average of the
	// episode costs that KP and KD read, in [0, 1). Default 0 (the last episode).
	Smoothing float64
}

// withDefaults fills in the defaults and checks the values.
func (c Constraint) withDefaults() (Constraint, error) {
	if c.LearningRate == 0 && c.KP == 0 {
		c.LearningRate = 0.01
	}
	if err := c.controller().Validate("sac: Constraint"); err != nil {
		return c, err
	}
	return c, nil
}

// controller returns the multiplier's controller.
func (c Constraint) controller() lagrange.Controller {
	return lagrange.Controller{Limit: c.Limit, KI: c.LearningRate, KP: c.KP, KD: c.KD, Smoothing: c.Smoothing}
}

// errNoCostReport is returned when a constrained run gets an environment without
// per-step costs.
var errNoCostReport = errors.New("sac: a constrained run needs an environment that reports the cost of each step, such as env.WithCost")

// extraCost is a constraint after the first of Config.Constraints: its cost
// critic with a target, the optimizer, the multiplier and its controller, and
// the cost of the episode in progress and of the finished ones.
type extraCost struct {
	cfg    Constraint
	cq, tq *nn.Network
	step   nn.Step
	lambda float64
	dual   lagrange.State
	epCost float64
	costs  []float64
}

func newExtraCost(c Constraint, inputs int, cfg Config, netRng *rand.Rand) (*extraCost, error) {
	cq, err := nn.New(nn.Config{
		Inputs: inputs, Hidden: cfg.Hidden, Outputs: 1,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
	})
	if err != nil {
		return nil, fmt.Errorf("sac: cost critic: %w", err)
	}
	return &extraCost{cfg: c, cq: cq, tq: cq.Clone(),
		step: nn.Step{Optimizer: nn.Adam(cfg.Beta1, 0.999, 1e-8), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}}, nil
}

// finish ends an episode: its cost moves the multiplier.
func (x *extraCost) finish() {
	x.costs = append(x.costs, x.epCost)
	x.dual = x.cfg.controller().Step(x.dual, x.epCost)
	x.lambda = x.dual.Lambda
	x.epCost = 0
}

// extraConstraints returns the constraints after the first of Constraints.
func (c Config) extraConstraints() []Constraint {
	if len(c.Constraints) < 2 {
		return nil
	}
	return c.Constraints[1:]
}

// lambdasOf returns the multipliers of every constraint; nil without one.
func lambdasOf(cfg Config, first float64, extra []*extraCost) []float64 {
	if cfg.Constraint == nil {
		return nil
	}
	out := []float64{first}
	for _, x := range extra {
		out = append(out, x.lambda)
	}
	return out
}

// allCostsOf returns the episode costs of every constraint.
func allCostsOf(first []float64, extra []*extraCost) [][]float64 {
	out := [][]float64{slices.Clone(first)}
	for _, x := range extra {
		out = append(out, slices.Clone(x.costs))
	}
	return out
}
