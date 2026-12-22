package bandit

import (
	"fmt"
	"math"
)

// LinUCB picks the action with the highest upper confidence bound on its
// predicted reward: θ_aᵀx + alpha·√(xᵀA_a⁻¹x). Uncertain actions are tried
// until the models are sure of them. The choice is deterministic, so its
// probability is 1 for the chosen action and 0 for the others. Logs made with
// LinUCB therefore cannot judge other policies off-policy, which
// [github.com/breskos/gopher-reward/ope] reports as an effective sample size of
// one for every matching record.
type LinUCB struct {
	base
	alpha float64
}

// NewLinUCB returns a LinUCB learner. alpha is the width of the confidence
// bound and must be finite and not negative; zero makes the learner greedy.
func NewLinUCB(cfg Config, alpha float64) (*LinUCB, error) {
	if err := validateNonNegative("alpha", alpha); err != nil {
		return nil, err
	}
	b, err := newBase(cfg)
	if err != nil {
		return nil, err
	}
	return &LinUCB{base: b, alpha: alpha}, nil
}

// Alpha returns the width of the confidence bound.
func (l *LinUCB) Alpha() float64 { return l.alpha }

// Act chooses the action with the highest upper confidence bound for x.
func (l *LinUCB) Act(x []float64) (Choice, error) {
	ucb, err := l.bounds(x)
	if err != nil {
		return Choice{}, err
	}
	a := argmax(ucb)
	return Choice{Action: a, Probability: 1}, nil
}

// Probabilities is one for the action with the highest bound and zero otherwise.
func (l *LinUCB) Probabilities(x []float64) ([]float64, error) {
	ucb, err := l.bounds(x)
	if err != nil {
		return nil, err
	}
	out := make([]float64, l.actions)
	out[argmax(ucb)] = 1
	return out, nil
}

// Bounds returns the upper confidence bound of every action for x.
func (l *LinUCB) Bounds(x []float64) ([]float64, error) {
	return l.bounds(x)
}

func (l *LinUCB) bounds(x []float64) ([]float64, error) {
	if err := l.checkContext(x); err != nil {
		return nil, err
	}
	out := make([]float64, l.actions)
	for a, m := range l.models {
		mean, err := m.Predict(x)
		if err != nil {
			return nil, fmt.Errorf("bandit: predict: %w", err)
		}
		v, err := m.Variance(x)
		if err != nil {
			return nil, fmt.Errorf("bandit: variance: %w", err)
		}
		out[a] = mean + l.alpha*math.Sqrt(math.Max(v, 0))
	}
	return out, nil
}
