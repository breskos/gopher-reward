package bandit

import (
	"math"
	"math/rand/v2"
)

// pricingPrices are the candidate prices of the feature pricing task.
var pricingPrices = func() []float64 {
	p := make([]float64, 20)
	for i := range p {
		p[i] = 1 + 5*float64(i)/19
	}
	return p
}()

// featurePricing is the synthetic pricing task of the shared-model gate: a
// customer with a segment s uniform in [0, 1] buys at price p with an expected
// revenue p − 0.15p² + 0.05·s·p², observed with Gaussian noise of standard
// deviation 0.5. The optimal price is 1/(0.3 − 0.1s), between 3.3 and 5. The
// features of a price are (1, p, p², s·p²), so the revenue is linear in them.
type featurePricing struct{ rng *rand.Rand }

func (featurePricing) revenue(p, s float64) float64 { return p - 0.15*p*p + 0.05*s*p*p }

func (t featurePricing) segment() float64 { return t.rng.Float64() }

func (featurePricing) features(s float64) [][]float64 {
	out := make([][]float64, len(pricingPrices))
	for i, p := range pricingPrices {
		out[i] = []float64{1, p, p * p, s * p * p}
	}
	return out
}

func (t featurePricing) best(s float64) float64 {
	best := math.Inf(-1)
	for _, p := range pricingPrices {
		best = math.Max(best, t.revenue(p, s))
	}
	return best
}

// roundsTo95 plays rounds of the pricing task with choose and learn and
// returns the first round after which the mean expected revenue of the last
// 200 rounds is at least 99 % of the optimal mean over them, or rounds+1.
func roundsTo99(seed uint64, rounds int, choose func(s float64) (int, error), learn func(s float64, a int, r float64) error) (int, error) {
	t := featurePricing{rng: rand.New(rand.NewPCG(seed, 31))}
	const window = 200
	got := make([]float64, 0, rounds)
	opt := make([]float64, 0, rounds)
	sumGot, sumOpt := 0.0, 0.0
	for i := range rounds {
		s := t.segment()
		a, err := choose(s)
		if err != nil {
			return 0, err
		}
		p := pricingPrices[a]
		e := t.revenue(p, s)
		if err := learn(s, a, e+0.5*t.rng.NormFloat64()); err != nil {
			return 0, err
		}
		got = append(got, e)
		opt = append(opt, t.best(s))
		sumGot += e
		sumOpt += opt[i]
		if i >= window {
			sumGot -= got[i-window]
			sumOpt -= opt[i-window]
		}
		if i >= window-1 && sumGot >= 0.99*sumOpt {
			return i + 1, nil
		}
	}
	return rounds + 1, nil
}

// sharedRounds and separateRounds are the rounds the shared and the separate
// models need on the pricing task.
func sharedRounds(seed uint64, rounds int, alpha float64) (int, error) {
	l, err := NewSharedLinUCB(SharedConfig{Dim: 4, Alpha: alpha})
	if err != nil {
		return 0, err
	}
	task := featurePricing{}
	return roundsTo99(seed, rounds,
		func(s float64) (int, error) { c, err := l.Act(task.features(s)); return c.Action, err },
		func(s float64, a int, r float64) error { return l.Update(task.features(s)[a], r) })
}

func separateRounds(seed uint64, rounds int, alpha float64) (int, error) {
	l, err := NewLinUCB(Config{Actions: len(pricingPrices), Dim: 2, Seed: seed}, alpha)
	if err != nil {
		return 0, err
	}
	return roundsTo99(seed, rounds,
		func(s float64) (int, error) { c, err := l.Act([]float64{1, s}); return c.Action, err },
		func(s float64, a int, r float64) error { return l.Update([]float64{1, s}, a, r) })
}

// bumpTask is the non-linear task of the neural gate: each round offers 10
// candidates with features uniform in [−1, 1]³, and the reward of x is
// exp(−2‖x − c‖²) for c = (0.5, −0.3, 0.2), observed with Gaussian noise of
// standard deviation 0.1. It peaks at c, so a linear model of x cannot rank
// the candidates on both sides of the peak.
type bumpTask struct{ rng *rand.Rand }

func (bumpTask) reward(x []float64) float64 {
	c := [3]float64{0.5, -0.3, 0.2}
	d := 0.0
	for i, v := range x {
		d += (v - c[i]) * (v - c[i])
	}
	return math.Exp(-2 * d)
}

func (t bumpTask) candidates() [][]float64 {
	out := make([][]float64, 10)
	for a := range out {
		out[a] = []float64{2*t.rng.Float64() - 1, 2*t.rng.Float64() - 1, 2*t.rng.Float64() - 1}
	}
	return out
}

// playBump plays the rounds and returns the reward of the learner's choices
// over the last `last` rounds divided by the oracle's over them.
func playBump(l FeatureLearner, seed uint64, rounds, last int) (float64, error) {
	t := bumpTask{rng: rand.New(rand.NewPCG(seed, 41))}
	got, best := 0.0, 0.0
	for i := range rounds {
		fs := t.candidates()
		c, err := l.Act(fs)
		if err != nil {
			return 0, err
		}
		r := t.reward(fs[c.Action])
		if err := l.Update(fs[c.Action], r+0.1*t.rng.NormFloat64()); err != nil {
			return 0, err
		}
		if i >= rounds-last {
			got += r
			m := 0.0
			for _, f := range fs {
				m = math.Max(m, t.reward(f))
			}
			best += m
		}
	}
	return got / best, nil
}
