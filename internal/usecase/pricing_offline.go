package usecase

import (
	"math/rand/v2"
	"strconv"

	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// PricingLogger is the logging policy of the pricing log: with probability 0.7
// it sets the price that it prefers for the segment (price 6 for segment 0, 4
// for segment 1, both suboptimal), otherwise a uniformly random price. Its
// propensities are therefore known exactly.
func (p Pricing) PricingLogger(segment int) []float64 {
	probs := make([]float64, p.Actions())
	for a := range probs {
		probs[a] = 0.3 / float64(p.Actions())
	}
	preferred := 1
	if segment == 1 {
		preferred = 0
	}
	probs[preferred] += 0.7
	return probs
}

// LogPricing draws n customers and the logged price decisions of PricingLogger.
// The rule and the log are reproducible from the seed.
func (p Pricing) LogPricing(seed uint64, n int) []transition.Transition {
	rng := rand.New(rand.NewPCG(seed, 13))
	out := make([]transition.Transition, n)
	for i := range out {
		seg := p.Segment(rng)
		probs := p.PricingLogger(seg)
		u, acc, arm := rng.Float64(), 0.0, len(probs)-1
		for a, q := range probs {
			acc += q
			if u < acc {
				arm = a
				break
			}
		}
		out[i] = transition.Transition{
			State:       p.Context(seg),
			Action:      []float64{float64(arm)},
			Reward:      p.Sample(rng, seg, arm),
			NextState:   p.Context(seg),
			Done:        true,
			Probability: probs[arm],
		}
	}
	return out
}

// PricingCandidate is a policy judged on the pricing log.
type PricingCandidate struct {
	Name  string
	Probs func(segment int) []float64
}

// PricingCandidates are the fixed prices and the segment-wise best price (an oracle: it uses the true values).
func (p Pricing) PricingCandidates() []PricingCandidate {
	var out []PricingCandidate
	for a := range p.Actions() {
		arm := a
		out = append(out, PricingCandidate{Name: "fixed price " + ftoa(p.Prices[arm]), Probs: func(int) []float64 {
			probs := make([]float64, p.Actions())
			probs[arm] = 1
			return probs
		}})
	}
	out = append(out, PricingCandidate{Name: "best price per segment (oracle)", Probs: func(seg int) []float64 {
		probs := make([]float64, p.Actions())
		probs[p.BestArm(seg)] = 1
		return probs
	}})
	return out
}

func ftoa(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// PricingTrial is the estimate of a candidate on the log, with its true value.
type PricingTrial struct {
	Name     string
	Truth    float64
	Estimate string
	Value    float64
	Low, Up  float64
}

// EvaluatePricing judges every candidate on the log with IPS, SNIPS and DR.
func (p Pricing) EvaluatePricing(data []transition.Transition, seed uint64) ([]PricingTrial, error) {
	model, err := ope.FitRewardModel(data, p.Actions(), 1e-3)
	if err != nil {
		return nil, err
	}
	var out []PricingTrial
	for _, c := range p.PricingCandidates() {
		probsOf := func(x []float64) []float64 {
			seg := 0
			if x[1] == 1 {
				seg = 1
			}
			return c.Probs(seg)
		}
		truth := p.Value(c.Probs)
		opt := ope.Options{Bootstrap: 300, Seed: seed}
		ips, err := ope.IPS(data, probsOf, opt)
		if err != nil {
			return nil, err
		}
		snips, err := ope.SNIPS(data, probsOf, opt)
		if err != nil {
			return nil, err
		}
		dr, err := ope.DR(data, probsOf, model, opt)
		if err != nil {
			return nil, err
		}
		for _, e := range []struct {
			kind string
			est  ope.Estimate
		}{{"ips", ips}, {"snips", snips}, {"dr", dr}} {
			out = append(out, PricingTrial{Name: c.Name, Truth: truth, Estimate: e.kind, Value: e.est.Value, Low: e.est.Low, Up: e.est.High})
		}
	}
	return out, nil
}
