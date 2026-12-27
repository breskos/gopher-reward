package bandit

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/linalg"
)

// DefaultLambda is the ridge regularization used when Config.Lambda is zero.
const DefaultLambda = 1.0

// Config describes the problem a learner solves.
type Config struct {
	// Actions is the number of actions, at least 1.
	Actions int
	// Dim is the number of features of a context, at least 1. Add a constant
	// feature to a context to learn an intercept.
	Dim int
	// Lambda is the ridge regularization. It is positive; zero selects
	// DefaultLambda. A larger value makes the models trust the data less.
	Lambda float64
	// Seed makes the random choices of the learner reproducible.
	Seed uint64
}

// Choice is an action with the probability the policy chose it with.
type Choice struct {
	Action      int
	Probability float64
}

// Learner chooses actions and learns from their rewards.
type Learner interface {
	// Act chooses an action for the context x.
	Act(x []float64) (Choice, error)
	// Update learns from the reward of action for the context x. Updates are
	// applied one record at a time.
	Update(x []float64, action int, reward float64) error
	// Probabilities returns the probability of every action in the context x
	// under the policy of the learner. The probabilities sum to one.
	Probabilities(x []float64) ([]float64, error)
	// Actions returns the number of actions.
	Actions() int
}

// base holds the per-action models shared by all learners.
type base struct {
	actions int
	dim     int
	models  []*linalg.Ridge
	src     *rand.PCG
	rng     *rand.Rand
}

func newBase(cfg Config) (base, error) {
	if cfg.Actions < 1 {
		return base{}, cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: need at least one action, got %d; set Actions to the number of choices", cfg.Actions))
	}
	if cfg.Dim < 1 {
		return base{}, cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: need at least one feature, got %d; set Dim to the length of the context vector, or 1 with no context", cfg.Dim))
	}
	lambda := cfg.Lambda
	if lambda == 0 {
		lambda = DefaultLambda
	}
	src := rand.NewPCG(cfg.Seed, 0x6a09e667f3bcc908)
	b := base{
		actions: cfg.Actions,
		dim:     cfg.Dim,
		models:  make([]*linalg.Ridge, cfg.Actions),
		src:     src,
		rng:     rand.New(src),
	}
	for k := range b.models {
		m, err := linalg.NewRidge(cfg.Dim, lambda)
		if err != nil {
			return base{}, fmt.Errorf("bandit: %w", err)
		}
		b.models[k] = m
	}
	return b, nil
}

// Actions returns the number of actions.
func (b *base) Actions() int { return b.actions }

// Update learns from one record.
func (b *base) Update(x []float64, action int, reward float64) error {
	if err := b.checkAction(action); err != nil {
		return err
	}
	if err := b.models[action].Update(x, reward); err != nil {
		return fmt.Errorf("bandit: update: %w", err)
	}
	return nil
}

// Estimate returns the predicted reward of every action for the context x.
func (b *base) Estimate(x []float64) ([]float64, error) {
	out := make([]float64, b.actions)
	for k, m := range b.models {
		v, err := m.Predict(x)
		if err != nil {
			return nil, fmt.Errorf("bandit: predict: %w", err)
		}
		out[k] = v
	}
	return out, nil
}

// Coefficients returns the coefficients of the model of every action.
func (b *base) Coefficients() [][]float64 {
	out := make([][]float64, b.actions)
	for k, m := range b.models {
		out[k] = m.Theta()
	}
	return out
}

// Count returns the number of records each action has learned from.
func (b *base) Count(action int) (int, error) {
	if err := b.checkAction(action); err != nil {
		return 0, err
	}
	return b.models[action].Count(), nil
}

func (b *base) checkAction(a int) error {
	if a < 0 || a >= b.actions {
		return fmt.Errorf("bandit: action %d outside [0, %d); actions are indices from 0 to %d", a, b.actions, b.actions-1)
	}
	return nil
}

func (b *base) checkContext(x []float64) error {
	if len(x) != b.dim {
		return fmt.Errorf("bandit: context has %d features, the learner expects %d; pass one value per feature", len(x), b.dim)
	}
	for i, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("bandit: feature %d is not finite: %v; replace NaN and infinite features before the call", i, v)
		}
	}
	return nil
}

// argmax returns the index of the largest value; ties go to the lowest index.
func argmax(v []float64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func validateNonNegative(name string, v float64) error {
	if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 {
		return cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: %s must be finite and not negative, got %v", name, v))
	}
	return nil
}
