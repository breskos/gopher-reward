package reward

import (
	"errors"
	"fmt"
	"math"
	"sync"
)

// Context describes one transition for a reward function. Slices are shared
// with the caller: a reward must not modify them.
type Context struct {
	// State is the observation before the step.
	State []float64
	// Action is the action taken in State.
	Action []float64
	// NextState is the observation after the step.
	NextState []float64
	// Done reports that the episode ended with this step.
	Done bool
	// Outcome holds what the application observed about the step, by name, for
	// example {"clicked": 1} for a recommendation. It is nil for environments
	// that report nothing extra.
	Outcome map[string]float64
}

// Reward scores a transition as a number. Higher is better.
type Reward interface {
	Score(c Context) float64
}

// Func adapts a function to the Reward interface.
type Func func(c Context) float64

// Score calls f.
func (f Func) Score(c Context) float64 { return f(c) }

var errNilReward = errors.New("reward: a nil Reward was given")

// Term is a named, weighted part of a Sum.
type Term struct {
	Name   string
	Weight float64
	Reward Reward
}

// Sum is a weighted sum of named terms. Its Breakdown shows the value of every
// term, so one can see which part drives the reward. A Sum is safe for
// concurrent use if its terms are.
type Sum struct {
	terms []Term
}

// NewSum returns the weighted sum of terms. It returns an error if there are no
// terms, a name is empty or used twice, a Reward is nil or a weight is not
// finite.
func NewSum(terms ...Term) (*Sum, error) {
	if len(terms) == 0 {
		return nil, errors.New("reward: NewSum needs at least one term; a sum of no terms is always zero")
	}
	seen := make(map[string]bool, len(terms))
	for _, t := range terms {
		switch {
		case t.Name == "":
			return nil, errors.New("reward: a term has an empty name; names label the terms in reports")
		case seen[t.Name]:
			return nil, fmt.Errorf("reward: term %q is given twice; each term needs its own name", t.Name)
		case t.Reward == nil:
			return nil, fmt.Errorf("reward: term %q has no Reward: %w; give every term a reward function", t.Name, errNilReward)
		case !finite(t.Weight):
			return nil, fmt.Errorf("reward: term %q has weight %v, which is not finite; use a finite weight, 1 keeps the term as it is", t.Name, t.Weight)
		}
		seen[t.Name] = true
	}
	return &Sum{terms: append([]Term(nil), terms...)}, nil
}

// Names returns the names of the terms in the order they were given.
func (s *Sum) Names() []string {
	names := make([]string, len(s.terms))
	for i, t := range s.terms {
		names[i] = t.Name
	}
	return names
}

// Score returns the weighted sum of the terms.
func (s *Sum) Score(c Context) float64 {
	total := 0.0
	for _, t := range s.terms {
		total += t.Weight * t.Reward.Score(c)
	}
	return total
}

// Breakdown returns the total reward and the weighted value of every term by
// name. The total equals Score.
func (s *Sum) Breakdown(c Context) (float64, map[string]float64) {
	parts := make(map[string]float64, len(s.terms))
	total := 0.0
	for _, t := range s.terms {
		v := t.Weight * t.Reward.Score(c)
		parts[t.Name] = v
		total += v
	}
	return total, parts
}

// NewLimit returns a penalty for a cost above a budget: -penalty*max(0,
// cost(c)-budget). It is zero while the cost stays within the budget. budget
// must be finite and penalty must be finite and not negative.
func NewLimit(cost func(Context) float64, budget, penalty float64) (Reward, error) {
	if cost == nil {
		return nil, errors.New("reward: NewLimit needs a cost function; it returns the cost of a step that counts against the budget")
	}
	if !finite(budget) {
		return nil, fmt.Errorf("reward: NewLimit budget %v is not finite; set a finite budget for the total cost", budget)
	}
	if !finite(penalty) || penalty < 0 {
		return nil, fmt.Errorf("reward: NewLimit penalty must be finite and not negative, got %v; it is subtracted when the budget is exceeded", penalty)
	}
	return Func(func(c Context) float64 {
		over := cost(c) - budget
		if over <= 0 {
			return 0
		}
		return -penalty * over
	}), nil
}

// NewForbid returns -penalty for a step that forbidden reports as not allowed
// and zero otherwise. penalty must be finite and not negative.
func NewForbid(forbidden func(Context) bool, penalty float64) (Reward, error) {
	if forbidden == nil {
		return nil, errors.New("reward: NewForbid needs a predicate; it returns true for a forbidden state or action")
	}
	if !finite(penalty) || penalty < 0 {
		return nil, fmt.Errorf("reward: NewForbid penalty must be finite and not negative, got %v; it is subtracted for each forbidden step", penalty)
	}
	return Func(func(c Context) float64 {
		if forbidden(c) {
			return -penalty
		}
		return 0
	}), nil
}

// NewClip limits the reward of r to [lo, hi]. lo must not be greater than hi
// and neither may be NaN; infinite bounds mean no limit.
func NewClip(r Reward, lo, hi float64) (Reward, error) {
	if r == nil {
		return nil, errNilReward
	}
	if math.IsNaN(lo) || math.IsNaN(hi) || lo > hi {
		return nil, fmt.Errorf("reward: NewClip needs lo <= hi, got [%v, %v]; swap the bounds", lo, hi)
	}
	return Func(func(c Context) float64 {
		return math.Min(math.Max(r.Score(c), lo), hi)
	}), nil
}

// Normalizer scales the rewards of an inner Reward to zero mean and unit
// variance, using the running statistics of all rewards it has seen. Its
// statistics change with every call, so it is safe for concurrent use but its
// output depends on the order of the calls. Non-finite rewards are returned as
// zero and are not counted.
type Normalizer struct {
	inner Reward
	eps   float64

	mu    sync.Mutex
	count int
	mean  float64
	m2    float64
}

// NewNormalizer returns a Normalizer of r. eps is added to the variance to
// avoid dividing by zero and must be positive.
func NewNormalizer(r Reward, eps float64) (*Normalizer, error) {
	if r == nil {
		return nil, errNilReward
	}
	if !finite(eps) || eps <= 0 {
		return nil, fmt.Errorf("reward: NewNormalizer eps must be positive, got %v; it keeps the division safe, 1e-8 is a common choice", eps)
	}
	return &Normalizer{inner: r, eps: eps}, nil
}

// Score updates the statistics with the reward of r and returns that reward
// normalized with the updated statistics.
func (n *Normalizer) Score(c Context) float64 {
	raw := n.inner.Score(c)
	if !finite(raw) {
		return 0
	}
	n.mu.Lock()
	defer n.mu.Unlock()
	n.count++
	delta := raw - n.mean
	n.mean += delta / float64(n.count)
	n.m2 += delta * (raw - n.mean)
	variance := 0.0
	if n.count > 1 {
		variance = n.m2 / float64(n.count)
	}
	return (raw - n.mean) / math.Sqrt(variance+n.eps)
}

// Stats returns the number of rewards seen, their mean and their standard
// deviation.
func (n *Normalizer) Stats() (count int, mean, std float64) {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.count > 1 {
		std = math.Sqrt(n.m2 / float64(n.count))
	}
	return n.count, n.mean, std
}

// NewShaping adds potential-based shaping to r: the reward becomes r + gamma *
// potential(next state) - potential(state). The potential of the state after a
// terminal step is zero. Potential-based shaping does not change which policy
// is best, as long as gamma is the discount factor of the agent. gamma must be
// in [0, 1] and potential must not be nil.
func NewShaping(r Reward, potential func([]float64) float64, gamma float64) (Reward, error) {
	if r == nil {
		return nil, errNilReward
	}
	if potential == nil {
		return nil, errors.New("reward: NewShaping needs a potential function; it maps a state to its potential")
	}
	if !finite(gamma) || gamma < 0 || gamma > 1 {
		return nil, fmt.Errorf("reward: NewShaping gamma must be in [0, 1], got %v; it must match the discount of the learner", gamma)
	}
	return Func(func(c Context) float64 {
		next := 0.0
		if !c.Done {
			next = potential(c.NextState)
		}
		return r.Score(c) + gamma*next - potential(c.State)
	}), nil
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
