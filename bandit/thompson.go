package bandit

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-reward/internal/cfgerr"
)

// thompsonMinSD keeps the standard deviation of every posterior away from zero,
// which happens for the zero context only.
const thompsonMinSD = 1e-9

// thompsonMinProb keeps every probability positive, so logged propensities are
// never zero. It only matters when the posterior of an action is negligible.
const thompsonMinProb = 1e-12

// thompsonGrid is the number of Simpson intervals of the quadrature.
const thompsonGrid = 400

// Thompson draws the coefficients of every action from their Gaussian posterior
// N(θ_a, scale²·A_a⁻¹) and picks the action with the best draw.
//
// The score of an action in a context is a Gaussian with mean θ_aᵀx and
// standard deviation scale·√(xᵀA_a⁻¹x). The scores of different actions are
// independent, so the probability that action a wins has an exact one-dimensional
// form, ∫ φ_a(s) ∏_{b≠a} Φ_b(s) ds, which Thompson evaluates by Simpson's rule
// on a fixed grid. The probabilities are therefore deterministic, accurate to
// about 1e-9, and cost O(K²·400) per context. Act draws the action from these
// probabilities, which is the same as drawing the coefficients and taking the
// best score.
type Thompson struct {
	base
	scale float64
}

// NewThompson returns a Thompson sampling learner. scale sets the width of the
// posterior and must be positive; 1 is the usual choice.
func NewThompson(cfg Config, scale float64) (*Thompson, error) {
	if math.IsNaN(scale) || math.IsInf(scale, 0) || scale <= 0 {
		return nil, cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: scale must be positive and finite, got %v; it sets the width of the posterior samples, 1 is a common choice", scale))
	}
	b, err := newBase(cfg)
	if err != nil {
		return nil, err
	}
	return &Thompson{base: b, scale: scale}, nil
}

// Scale returns the width of the posterior.
func (t *Thompson) Scale() float64 { return t.scale }

// Act chooses an action with the probabilities of Probabilities and reports
// that probability, so the logged propensity is exact.
func (t *Thompson) Act(x []float64) (Choice, error) {
	probs, err := t.Probabilities(x)
	if err != nil {
		return Choice{}, err
	}
	return pick(probs, t.rng.Float64()), nil
}

// pick returns the action whose cumulative probability first exceeds u. If the
// probabilities add up to slightly less than one, the last action is taken.
func pick(probs []float64, u float64) Choice {
	acc := 0.0
	for a, p := range probs {
		acc += p
		if u < acc {
			return Choice{Action: a, Probability: p}
		}
	}
	last := len(probs) - 1
	return Choice{Action: last, Probability: probs[last]}
}

// Probabilities returns the exact probability that every action has the best
// draw in the context x. The probabilities sum to one and are positive.
func (t *Thompson) Probabilities(x []float64) ([]float64, error) {
	if err := t.checkContext(x); err != nil {
		return nil, err
	}
	mu := make([]float64, t.actions)
	sd := make([]float64, t.actions)
	for a, m := range t.models {
		mean, err := m.Predict(x)
		if err != nil {
			return nil, fmt.Errorf("bandit: predict: %w", err)
		}
		v, err := m.Variance(x)
		if err != nil {
			return nil, fmt.Errorf("bandit: variance: %w", err)
		}
		mu[a] = mean
		sd[a] = math.Max(t.scale*math.Sqrt(math.Max(v, 0)), thompsonMinSD)
	}

	out := make([]float64, t.actions)
	total := 0.0
	for a := range out {
		out[a] = winProbability(a, mu, sd)
		total += out[a]
	}
	for a := range out {
		out[a] = math.Max(out[a]/total, thompsonMinProb)
	}
	return out, nil
}

// winProbability returns ∫ φ_a(s) ∏_{b≠a} Φ_b(s) ds for independent normal
// scores with means mu and standard deviations sd, by Simpson's rule over the
// range where φ_a has its mass.
func winProbability(a int, mu, sd []float64) float64 {
	lo, hi := mu[a]-8*sd[a], mu[a]+8*sd[a]
	h := (hi - lo) / thompsonGrid
	sum := 0.0
	for i := 0; i <= thompsonGrid; i++ {
		s := lo + float64(i)*h
		f := normalPDF((s-mu[a])/sd[a]) / sd[a]
		for b := range mu {
			if b != a {
				f *= normalCDF((s - mu[b]) / sd[b])
			}
		}
		w := 2.0
		switch {
		case i == 0 || i == thompsonGrid:
			w = 1
		case i%2 == 1:
			w = 4
		}
		sum += w * f
	}
	return sum * h / 3
}

func normalPDF(z float64) float64 {
	return math.Exp(-z*z/2) / math.Sqrt(2*math.Pi)
}

func normalCDF(z float64) float64 {
	return 0.5 * math.Erfc(-z/math.Sqrt2)
}
