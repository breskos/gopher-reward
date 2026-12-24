package usecase

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/bandit"
)

// Pricing is a shop that sets one of several prices to a customer from one of
// two segments. A customer buys with probability sigmoid(Intercept[segment] −
// Slope·price); the shop's profit per customer is the price if the customer
// buys and zero otherwise. The expected profit is known exactly, so every
// policy has a true value.
type Pricing struct {
	Prices    []float64
	Intercept [2]float64
	Slope     float64
}

// DefaultPricing is the use case of gopher-reward-data: prices 4, 6, 8 and 10;
// segment 0 is best served at 8, segment 1 at 4.
func DefaultPricing() Pricing {
	return Pricing{Prices: []float64{4, 6, 8, 10}, Intercept: [2]float64{3.5, 1.8}, Slope: 0.4}
}

// Actions is the number of prices.
func (p Pricing) Actions() int { return len(p.Prices) }

// Context is the features the learners see for a segment: a constant and the segment.
func (p Pricing) Context(segment int) []float64 { return []float64{1, float64(segment)} }

// Purchase is the probability that a customer of segment buys at arm's price.
func (p Pricing) Purchase(segment, arm int) float64 {
	return 1 / (1 + math.Exp(-(p.Intercept[segment] - p.Slope*p.Prices[arm])))
}

// Profit is the expected profit per customer of segment at arm's price.
func (p Pricing) Profit(segment, arm int) float64 {
	return p.Prices[arm] * p.Purchase(segment, arm)
}

// BestArm is the price with the highest expected profit for segment.
func (p Pricing) BestArm(segment int) int {
	best := 0
	for a := range p.Prices {
		if p.Profit(segment, a) > p.Profit(segment, best) {
			best = a
		}
	}
	return best
}

// Sample draws one customer of segment at arm's price and returns the profit.
func (p Pricing) Sample(rng *rand.Rand, segment, arm int) float64 {
	if rng.Float64() < p.Purchase(segment, arm) {
		return p.Prices[arm]
	}
	return 0
}

// Segment draws a segment; both segments are equally likely.
func (p Pricing) Segment(rng *rand.Rand) int {
	if rng.Float64() < 0.5 {
		return 0
	}
	return 1
}

// Value is the expected profit per customer of a policy that chooses probs(segment)
// for each segment, averaged over the segments.
func (p Pricing) Value(policy func(segment int) []float64) float64 {
	v := 0.0
	for seg := range 2 {
		probs := policy(seg)
		for a, q := range probs {
			v += 0.5 * q * p.Profit(seg, a)
		}
	}
	return v
}

// OptimalValue is the expected profit per customer of the best price per segment.
func (p Pricing) OptimalValue() float64 {
	return p.Value(func(seg int) []float64 {
		probs := make([]float64, p.Actions())
		probs[p.BestArm(seg)] = 1
		return probs
	})
}

// LearnerResult is the regret of one learner: the expected profit it gave up per
// customer, against the best price of each segment.
type LearnerResult struct {
	Name       string
	Regret     float64 // mean over all rounds
	LastRegret float64 // mean over the last tenth of the rounds
}

// PricingAlpha is the LinUCB exploration bonus and PricingScale the Thompson
// scale of the use case. The profits are up to 10, not 0 to 1 as in the bandit
// examples, so both are scaled up: with the bandit defaults of 0.5, LinUCB and
// Thompson stay on poor prices (see docs/usecases.md). The values were chosen on
// seeds 1 to 5 and checked on seeds 6 to 10.
const (
	PricingAlpha = 5
	PricingScale = 5
)

// RunPricing plays every learner for rounds customers and reports their regret.
// The learners see the segment and the sold profit only.
func RunPricing(seed uint64, rounds int) ([]LearnerResult, error) {
	return RunPricingTuned(seed, rounds, PricingAlpha, PricingScale)
}

// RunPricingAlpha is RunPricing with the LinUCB exploration bonus given and the
// default Thompson scale.
func RunPricingAlpha(seed uint64, rounds int, alpha float64) ([]LearnerResult, error) {
	return RunPricingTuned(seed, rounds, alpha, PricingScale)
}

// RunPricingTuned is RunPricing with the exploration of LinUCB and Thompson given.
func RunPricingTuned(seed uint64, rounds int, alpha, scale float64) ([]LearnerResult, error) {
	if rounds < 1 {
		return nil, fmt.Errorf("usecase: pricing needs at least one round, got %d", rounds)
	}
	p := DefaultPricing()
	cfg := bandit.Config{Actions: p.Actions(), Dim: 2, Seed: seed}
	eg, err := bandit.NewEpsilonGreedy(cfg, 0.1)
	if err != nil {
		return nil, err
	}
	ucb, err := bandit.NewLinUCB(cfg, alpha)
	if err != nil {
		return nil, err
	}
	ts, err := bandit.NewThompson(cfg, scale)
	if err != nil {
		return nil, err
	}
	var out []LearnerResult
	for _, l := range []struct {
		name string
		l    bandit.Learner
	}{{"epsilon-greedy", eg}, {"linucb", ucb}, {"thompson", ts}} {
		r, err := playPricing(p, l.l, rounds, seed)
		if err != nil {
			return nil, err
		}
		out = append(out, LearnerResult{Name: l.name, Regret: r.Regret, LastRegret: r.LastRegret})
	}
	return out, nil
}

func playPricing(p Pricing, l bandit.Learner, rounds int, seed uint64) (LearnerResult, error) {
	rng := rand.New(rand.NewPCG(seed, 5))
	var total, last float64
	tail := rounds / 10
	for i := range rounds {
		seg := p.Segment(rng)
		x := p.Context(seg)
		c, err := l.Act(x)
		if err != nil {
			return LearnerResult{}, err
		}
		reward := p.Sample(rng, seg, c.Action)
		if err := l.Update(x, c.Action, reward); err != nil {
			return LearnerResult{}, err
		}
		// Regret is measured in expectation, not on the sampled outcome.
		regret := p.Profit(seg, p.BestArm(seg)) - p.Profit(seg, c.Action)
		total += regret
		if i >= rounds-tail {
			last += regret
		}
	}
	return LearnerResult{Regret: total / float64(rounds), LastRegret: last / float64(tail)}, nil
}
