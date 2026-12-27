package usecase

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// Churn is a subscription service that offers a customer one of three retention
// actions: nothing, a 10 % discount, or a 20 % discount. A customer stays with
// probability sigmoid(B0 + B1·tenure + B2·usage + Effect[offer]·(1 − usage)), so
// an offer helps low-usage customers more. Staying earns Margin minus the cost of
// the offer; churning earns nothing. Tenure and usage are uniform on [0, 1].
type Churn struct {
	B0, B1, B2 float64
	Effect     [3]float64
	Cost       [3]float64
	Margin     float64
}

// DefaultChurn is the use case of gopher-reward-data.
func DefaultChurn() Churn {
	return Churn{B0: -1, B1: 1.5, B2: 1, Effect: [3]float64{0, 1, 2}, Cost: [3]float64{0, 1, 2.5}, Margin: 10}
}

// Actions is the number of offers.
func (c Churn) Actions() int { return 3 }

// Context is the feature vector that the estimators see: tenure and usage.
func (c Churn) Context(tenure, usage float64) []float64 { return []float64{tenure, usage} }

// Stay is the probability that a customer with the given tenure and usage stays after offer.
func (c Churn) Stay(tenure, usage float64, offer int) float64 {
	z := c.B0 + c.B1*tenure + c.B2*usage + c.Effect[offer]*(1-usage)
	return 1 / (1 + math.Exp(-z))
}

// Reward is the expected reward of an offer to a customer with the given tenure and usage.
func (c Churn) Reward(tenure, usage float64, offer int) float64 {
	return c.Stay(tenure, usage, offer) * (c.Margin - c.Cost[offer])
}

// Sample draws the outcome of an offer to a customer: the realised reward.
func (c Churn) Sample(rng *rand.Rand, tenure, usage float64, offer int) float64 {
	if rng.Float64() < c.Stay(tenure, usage, offer) {
		return c.Margin - c.Cost[offer]
	}
	return 0
}

// Truth is the expected reward per customer of a policy, computed by the
// midpoint rule on a 400 × 400 grid over tenure and usage. The integrand is
// smooth, so the grid error is far below the precision of the estimates.
func (c Churn) Truth(policy func(x []float64) []float64) float64 {
	const n = 400
	sum := 0.0
	for i := range n {
		tenure := (float64(i) + 0.5) / n
		for j := range n {
			usage := (float64(j) + 0.5) / n
			x := c.Context(tenure, usage)
			probs := policy(x)
			for a, q := range probs {
				sum += q * c.Reward(tenure, usage, a)
			}
		}
	}
	return sum / (n * n)
}

// Logger describes how the logged offers were chosen.
type Logger int

const (
	// Randomized offers a uniformly random action, with propensity 1/3 each.
	Randomized Logger = iota
	// Targeted offers nothing to customers with tenure above one half and a
	// 20 % discount to the others, always: no customer ever sees the other
	// actions, so most target policies have no support in the log.
	Targeted
)

// Logged draws n logged decisions of the logger, with the rewards that were realised.
func (c Churn) Logged(rng *rand.Rand, n int, logger Logger) []transition.Transition {
	out := make([]transition.Transition, n)
	for i := range out {
		tenure, usage := rng.Float64(), rng.Float64()
		var a int
		var prob float64
		switch logger {
		case Randomized:
			a, prob = rng.IntN(3), 1.0/3
		case Targeted:
			if tenure > 0.5 {
				a = 0
			} else {
				a = 2
			}
			prob = 1
		}
		out[i] = transition.Transition{
			State:       c.Context(tenure, usage),
			Action:      []float64{float64(a)},
			Reward:      c.Sample(rng, tenure, usage, a),
			NextState:   c.Context(tenure, usage),
			Done:        true,
			Probability: prob,
		}
	}
	return out
}

// ChurnPolicies are the target policies that the experiment judges on logged data.
func ChurnPolicies() map[string]func(x []float64) []float64 {
	one := func(a int) func([]float64) []float64 {
		return func([]float64) []float64 {
			p := make([]float64, 3)
			p[a] = 1
			return p
		}
	}
	return map[string]func([]float64) []float64{
		"never offer": one(0),
		"always 20 %": one(2),
		"20 % to low usage, nothing otherwise": func(x []float64) []float64 {
			if x[1] < 0.5 {
				return one(2)(x)
			}
			return one(0)(x)
		},
		"10 % to short tenure, nothing otherwise": func(x []float64) []float64 {
			if x[0] < 0.5 {
				return one(1)(x)
			}
			return one(0)(x)
		},
	}
}

// ChurnTrial is the outcome of one estimator on one logged data set.
type ChurnTrial struct {
	Policy   string
	Estimate string // "ips", "snips" or "dr"
	Value    float64
	Low, Up  float64
}

// EvaluateChurn judges the target policies on one logged data set with the three
// estimators and returns every trial. The reward model for DR is fitted on the same log.
func EvaluateChurn(data []transition.Transition, seed uint64) ([]ChurnTrial, error) {
	model, err := ope.FitRewardModel(data, 3, 1e-3)
	if err != nil {
		return nil, err
	}
	var out []ChurnTrial
	for name, pol := range ChurnPolicies() {
		target := ope.Probabilities(pol)
		opt := ope.Options{Bootstrap: 300, Seed: seed}
		ips, err := ope.IPS(data, target, opt)
		if err != nil {
			return nil, err
		}
		snips, err := ope.SNIPS(data, target, opt)
		if err != nil {
			return nil, err
		}
		dr, err := ope.DR(data, target, model, opt)
		if err != nil {
			return nil, err
		}
		for _, e := range []struct {
			kind string
			est  ope.Estimate
		}{{"ips", ips}, {"snips", snips}, {"dr", dr}} {
			out = append(out, ChurnTrial{Policy: name, Estimate: e.kind, Value: e.est.Value, Low: e.est.Low, Up: e.est.High})
		}
	}
	return out, nil
}
