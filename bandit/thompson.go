package bandit

import (
	"fmt"
	"math"
)

// thompsonDraws is the number of posterior draws used to estimate the
// probability of each action.
const thompsonDraws = 2000

// Thompson draws the coefficients of every action from their Gaussian posterior
// N(θ_a, scale²·A_a⁻¹) and picks the action with the best draw. The probability
// of an action is the chance that it wins a draw, which has no closed form: it
// is estimated from 2000 draws, and never reported as zero.
type Thompson struct {
	base
	scale float64
	// buffers reused by every draw
	scores []float64
	std    []float64
	theta  []float64
}

// NewThompson returns a Thompson sampling learner. scale sets the width of the
// posterior and must be positive; 1 is the usual choice.
func NewThompson(cfg Config, scale float64) (*Thompson, error) {
	if math.IsNaN(scale) || math.IsInf(scale, 0) || scale <= 0 {
		return nil, fmt.Errorf("bandit: scale must be positive and finite, got %v", scale)
	}
	b, err := newBase(cfg)
	if err != nil {
		return nil, err
	}
	return &Thompson{
		base:   b,
		scale:  scale,
		scores: make([]float64, cfg.Actions),
		std:    make([]float64, cfg.Dim),
		theta:  make([]float64, cfg.Dim),
	}, nil
}

// Scale returns the width of the posterior.
func (t *Thompson) Scale() float64 { return t.scale }

// Act draws one set of coefficients and picks the action with the best draw.
// The reported probability is the estimated chance of that action.
func (t *Thompson) Act(x []float64) (Choice, error) {
	if err := t.checkContext(x); err != nil {
		return Choice{}, err
	}
	scores, err := t.drawScores(x)
	if err != nil {
		return Choice{}, err
	}
	a := argmax(scores)
	probs, err := t.Probabilities(x)
	if err != nil {
		return Choice{}, err
	}
	return Choice{Action: a, Probability: probs[a]}, nil
}

// Probabilities estimates the chance of every action from 2000 posterior draws.
// Every entry is at least 1/2000, so logged propensities are never zero.
func (t *Thompson) Probabilities(x []float64) ([]float64, error) {
	if err := t.checkContext(x); err != nil {
		return nil, err
	}
	counts := make([]float64, t.actions)
	for range thompsonDraws {
		scores, err := t.drawScores(x)
		if err != nil {
			return nil, err
		}
		counts[argmax(scores)]++
	}
	out := make([]float64, t.actions)
	total := 0.0
	for a, c := range counts {
		out[a] = math.Max(c/thompsonDraws, 1.0/thompsonDraws)
		total += out[a]
	}
	for a := range out {
		out[a] /= total
	}
	return out, nil
}

// drawScores returns the score of every action for one posterior draw. The
// returned slice is reused by the next call.
func (t *Thompson) drawScores(x []float64) ([]float64, error) {
	for a, m := range t.models {
		for i := range t.std {
			t.std[i] = t.rng.NormFloat64()
		}
		if err := m.SampleInto(t.theta, t.std, t.scale); err != nil {
			return nil, fmt.Errorf("bandit: posterior of action %d: %w", a, err)
		}
		t.scores[a] = dot(t.theta, x)
	}
	return t.scores, nil
}

func dot(a, b []float64) float64 {
	s := 0.0
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func sqrt(v float64) float64 {
	if v < 0 {
		return 0
	}
	return math.Sqrt(v)
}
