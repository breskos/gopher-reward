package ope

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"

	"github.com/breskos/gopher-reward/internal/linalg"
	"github.com/breskos/gopher-reward/transition"
)

// Probabilities returns the probability of every action in the context x. The
// probabilities are non-negative and sum to one. [github.com/breskos/gopher-reward/bandit.Learner.Probabilities]
// has this form.
type Probabilities func(x []float64) []float64

// RewardModel predicts the reward of action in the context x. It is used by DR.
type RewardModel func(x []float64, action int) float64

// Options controls the estimators.
type Options struct {
	// MaxWeight clips every importance weight π(a|x)/μ(a|x) at this value. Clipping
	// trades bias for variance. Zero means no clipping.
	MaxWeight float64
	// Bootstrap is the number of resamples for the confidence interval. Zero
	// selects 1000.
	Bootstrap int
	// Seed makes the bootstrap reproducible.
	Seed uint64
}

// Estimate is the value of a policy with its 95 % bootstrap interval.
type Estimate struct {
	// Value is the estimated mean reward of the policy per step.
	Value float64
	// Low and High bound the 95 % percentile bootstrap interval.
	Low, High float64
	// N is the number of records used.
	N int
	// ESS is the effective sample size of the importance weights, (Σw)²/Σw².
	// It is close to N when the policies agree and near 1 when a few records
	// carry all the weight.
	ESS float64
}

// Contains reports whether v lies within the interval.
func (e Estimate) Contains(v float64) bool {
	return v >= e.Low && v <= e.High
}

// record is one step after the importance weight was computed.
type record struct {
	num float64 // numerator contribution
	den float64 // denominator contribution
	w   float64 // importance weight, for the effective sample size
}

// IPS estimates the value of target by inverse propensity scoring:
// the mean of π(a|x)·r/μ(a|x).
func IPS(data []transition.Transition, target Probabilities, opt Options) (Estimate, error) {
	recs, err := prepare(data, target, opt, nil, false)
	if err != nil {
		return Estimate{}, err
	}
	return summarize(recs, opt)
}

// SNIPS estimates the value of target by self-normalized inverse propensity
// scoring: Σw·r / Σw.
func SNIPS(data []transition.Transition, target Probabilities, opt Options) (Estimate, error) {
	recs, err := prepare(data, target, opt, nil, true)
	if err != nil {
		return Estimate{}, err
	}
	return summarize(recs, opt)
}

// DR estimates the value of target by the doubly robust estimator: the reward
// model's expectation under the target policy, plus the importance-weighted
// correction of its error on the logged action.
func DR(data []transition.Transition, target Probabilities, model RewardModel, opt Options) (Estimate, error) {
	if model == nil {
		return Estimate{}, errors.New("ope: DR needs a reward model; fit one on the logged data with FitRewardModel, or use IPS or SNIPS, which need no model")
	}
	recs, err := prepare(data, target, opt, model, false)
	if err != nil {
		return Estimate{}, err
	}
	return summarize(recs, opt)
}

// FitRewardModel fits a ridge regression per action on the states and rewards of
// data and returns it as a RewardModel. Actions without records predict zero.
// The model is fitted on the same data it is evaluated on, which adds a small
// bias that shrinks with the amount of data; the doubly robust estimate stays
// consistent when the propensities are right.
func FitRewardModel(data []transition.Transition, actions int, lambda float64) (RewardModel, error) {
	if actions < 1 {
		return nil, fmt.Errorf("ope: need at least one action, got %d; the actions are indices 0 to n-1, so n is the number of choices", actions)
	}
	if len(data) == 0 {
		return nil, errors.New("ope: no data to fit the reward model; pass the logged transitions, one per decision")
	}
	dim := len(data[0].State)
	models := make([]*linalg.Ridge, actions)
	for k := range models {
		m, err := linalg.NewRidge(dim, lambda)
		if err != nil {
			return nil, fmt.Errorf("ope: %w", err)
		}
		models[k] = m
	}
	for i, t := range data {
		a, err := actionOf(t, actions)
		if err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
		if err := models[a].Update(t.State, t.Reward); err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
	}
	return func(x []float64, action int) float64 {
		if action < 0 || action >= actions {
			return 0
		}
		v, err := models[action].Predict(x)
		if err != nil {
			return 0
		}
		return v
	}, nil
}

// prepare checks the data and computes the per-record numerator and
// denominator. The importance weights are clipped at opt.MaxWeight.
func prepare(data []transition.Transition, target Probabilities, opt Options, model RewardModel, normalized bool) ([]record, error) {
	if len(data) == 0 {
		return nil, errors.New("ope: no data; pass at least one logged transition")
	}
	if target == nil {
		return nil, errors.New("ope: no target policy; pass the policy to evaluate as a function from state to action probabilities")
	}
	if opt.MaxWeight < 0 || math.IsNaN(opt.MaxWeight) {
		return nil, fmt.Errorf("ope: MaxWeight must not be negative, got %v; use 0 for no clipping of the importance weights", opt.MaxWeight)
	}
	if opt.Bootstrap < 0 {
		return nil, fmt.Errorf("ope: Bootstrap must not be negative, got %d; use 0 for no confidence interval", opt.Bootstrap)
	}

	var actions int
	recs := make([]record, len(data))
	for i, t := range data {
		if len(t.Action) != 1 {
			return nil, fmt.Errorf("ope: record %d: the action must hold one index for a discrete choice, has %d elements", i, len(t.Action))
		}
		if err := checkFinite(t); err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
		pi := target(t.State)
		if i == 0 {
			actions = len(pi)
			if actions == 0 {
				return nil, errors.New("ope: target policy returned no probabilities; it must return one per action")
			}
		}
		if len(pi) != actions {
			return nil, fmt.Errorf("ope: record %d: the target policy returns %d probabilities, the first record had %d; it must cover the same actions", i, len(pi), actions)
		}
		if err := checkDistribution(pi); err != nil {
			return nil, fmt.Errorf("ope: record %d: target policy: %w", i, err)
		}
		a, err := actionOf(t, actions)
		if err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
		if !(t.Probability > 0 && t.Probability <= 1) {
			return nil, fmt.Errorf("ope: record %d: logged probability %v must be in (0, 1]; record the probability with which the logging policy chose the action", i, t.Probability)
		}

		w := pi[a] / t.Probability
		if opt.MaxWeight > 0 && w > opt.MaxWeight {
			w = opt.MaxWeight
		}
		var num, den float64
		switch {
		case model != nil:
			dm := 0.0
			for k, p := range pi {
				if p > 0 {
					dm += p * model(t.State, k)
				}
			}
			num = dm + w*(t.Reward-model(t.State, a))
			den = 1
		case normalized:
			num, den = w*t.Reward, w
		default:
			num, den = w*t.Reward, 1
		}
		recs[i] = record{num: num, den: den, w: w}
	}
	return recs, nil
}

// summarize computes the value Σnum/Σden with a percentile bootstrap interval.
func summarize(recs []record, opt Options) (Estimate, error) {
	n := len(recs)
	sumNum, sumDen, sumW, sumW2 := 0.0, 0.0, 0.0, 0.0
	for _, r := range recs {
		sumNum += r.num
		sumDen += r.den
		sumW += r.w
		sumW2 += r.w * r.w
	}
	if sumW == 0 {
		return Estimate{}, errors.New("ope: no overlap: the target policy never takes a logged action, so all importance weights are zero; the logging policy must explore the actions the target takes")
	}
	// Every denominator is positive whenever sumW is, so the estimate is defined.
	est := Estimate{Value: sumNum / sumDen, N: n, ESS: sumW * sumW / sumW2}

	reps := opt.Bootstrap
	if reps == 0 {
		reps = 1000
	}
	rng := rand.New(rand.NewPCG(opt.Seed, 0xbb67ae8584caa73b))
	stats := make([]float64, reps)
	for b := range reps {
		var num, den float64
		for range n {
			r := recs[rng.IntN(n)]
			num += r.num
			den += r.den
		}
		if den == 0 {
			stats[b] = math.NaN()
			continue
		}
		stats[b] = num / den
	}
	valid := stats[:0]
	for _, s := range stats {
		if !math.IsNaN(s) {
			valid = append(valid, s)
		}
	}
	if len(valid) == 0 {
		return Estimate{}, errors.New("ope: bootstrap produced no valid estimates; the data has too little overlap for a confidence interval")
	}
	sort.Float64s(valid)
	est.Low = quantile(valid, 0.025)
	est.High = quantile(valid, 0.975)
	return est, nil
}

// quantile returns the q-quantile of the sorted values by nearest rank.
func quantile(sorted []float64, q float64) float64 {
	idx := int(math.Ceil(q*float64(len(sorted)))) - 1
	return sorted[min(max(idx, 0), len(sorted)-1)]
}

// actionOf reads the logged action index; prepare has checked the length.
func actionOf(t transition.Transition, actions int) (int, error) {
	v := t.Action[0]
	a := int(v)
	if float64(a) != v || a < 0 || a >= actions {
		return 0, fmt.Errorf("action %v is not an index in [0, %d)", v, actions)
	}
	return a, nil
}

func checkFinite(t transition.Transition) error {
	if math.IsNaN(t.Reward) || math.IsInf(t.Reward, 0) {
		return fmt.Errorf("reward %v is not finite", t.Reward)
	}
	for _, v := range t.State {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("state element %v is not finite", v)
		}
	}
	return nil
}

func checkDistribution(p []float64) error {
	sum := 0.0
	for a, v := range p {
		if math.IsNaN(v) || v < 0 || v > 1+1e-9 {
			return fmt.Errorf("probability of action %d is %v", a, v)
		}
		sum += v
	}
	if math.Abs(sum-1) > 1e-6 {
		return fmt.Errorf("probabilities sum to %v, not 1", sum)
	}
	return nil
}
