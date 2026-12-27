package ope

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/transition"
)

// The estimators of this file judge a policy whose actions change the states that
// follow, on logged episodes. The one-step estimators above are unbiased for a
// single decision; over a sequence the importance weights multiply, and the
// returns of later steps count as well. A log is a list of transitions in the
// order they happened, and an episode ends at a transition whose Done is set.
// The last transitions of a log without Done are not a finished episode; they
// are left out and counted by [Episodes].

// QFunc returns the action values of the target policy in the state: one value
// for every action. It returns an error when the state has the wrong size.
type QFunc func(state []float64) ([]float64, error)

// SeqOptions controls the sequential estimators.
type SeqOptions struct {
	// Gamma is the discount, in (0, 1]. Zero selects 1: undiscounted returns.
	Gamma float64
	// MaxWeight clips every per-step importance ratio π(a|s)/μ(a|s) at this value.
	// Clipping trades bias for variance. Zero means no clipping.
	MaxWeight float64
	// Bootstrap is the number of resamples of episodes for the interval. Zero
	// selects 1000.
	Bootstrap int
	// Seed makes the bootstrap reproducible.
	Seed uint64
}

func (o SeqOptions) gamma() (float64, error) {
	if o.Gamma == 0 {
		return 1, nil
	}
	if !(o.Gamma > 0 && o.Gamma <= 1) {
		return 0, fmt.Errorf("ope: Gamma must be in (0, 1], got %v; use 1 for undiscounted returns", o.Gamma)
	}
	return o.Gamma, nil
}

func (o SeqOptions) validate() error {
	if o.MaxWeight < 0 || math.IsNaN(o.MaxWeight) {
		return fmt.Errorf("ope: MaxWeight must not be negative, got %v; use 0 for no clipping", o.MaxWeight)
	}
	if o.Bootstrap < 0 {
		return fmt.Errorf("ope: Bootstrap must not be negative, got %d; use 0 for the default", o.Bootstrap)
	}
	_, err := o.gamma()
	return err
}

// Episodes splits a log into its finished episodes. It returns the episodes, in
// order, and the number of transitions at the end of the log that do not end an
// episode. The episodes share memory with data and must not be changed.
func Episodes(data []transition.Transition) (episodes [][]transition.Transition, unfinished int) {
	start := 0
	for i, t := range data {
		if t.Done {
			episodes = append(episodes, data[start:i+1])
			start = i + 1
		}
	}
	return episodes, len(data) - start
}

// episodeWeights holds the per-step importance ratios of one episode.
type episodeWeights struct {
	ratio []float64 // π(a_t|s_t)/μ(a_t|s_t), clipped
}

// seqPrepare checks an episode log and the target policy and returns the
// episodes with their importance ratios.
func seqPrepare(data []transition.Transition, target Probabilities, opt SeqOptions) ([][]transition.Transition, []episodeWeights, error) {
	if err := opt.validate(); err != nil {
		return nil, nil, err
	}
	if target == nil {
		return nil, nil, errors.New("ope: no target policy; pass the policy to evaluate as a function from state to action probabilities")
	}
	episodes, _ := Episodes(data) // the unfinished tail is left out, as the comment on Episodes says
	if len(episodes) == 0 {
		return nil, nil, fmt.Errorf("ope: no finished episode in %d transitions; an episode ends at a transition with Done set, so the log must contain at least one complete episode", len(data))
	}
	actions := -1
	weights := make([]episodeWeights, len(episodes))
	for e, ep := range episodes {
		w := episodeWeights{ratio: make([]float64, len(ep))}
		for s, t := range ep {
			pi := target(t.State)
			if actions < 0 {
				actions = len(pi)
				if actions == 0 {
					return nil, nil, errors.New("ope: target policy returned no probabilities; it must return one per action")
				}
			}
			if len(pi) != actions {
				return nil, nil, fmt.Errorf("ope: episode %d step %d: the target policy returns %d probabilities, the first step had %d; they must cover the same actions", e, s, len(pi), actions)
			}
			if err := checkDistribution(pi); err != nil {
				return nil, nil, fmt.Errorf("ope: episode %d step %d: target policy: %w", e, s, err)
			}
			if err := checkFinite(t); err != nil {
				return nil, nil, fmt.Errorf("ope: episode %d step %d: %w", e, s, err)
			}
			a, err := actionOf(t, actions)
			if err != nil {
				return nil, nil, fmt.Errorf("ope: episode %d step %d: %w", e, s, err)
			}
			if !(t.Probability > 0 && t.Probability <= 1) {
				return nil, nil, fmt.Errorf("ope: episode %d step %d: logged probability %v must be in (0, 1]", e, s, t.Probability)
			}
			r := pi[a] / t.Probability
			if opt.MaxWeight > 0 && r > opt.MaxWeight {
				r = opt.MaxWeight
			}
			w.ratio[s] = r
		}
		weights[e] = w
	}
	return episodes, weights, nil
}

// PDIS estimates the value of target by per-decision importance sampling: the
// discounted return of every episode, with each reward weighted by the product of
// the importance ratios up to its step. The reward of a step depends only on the
// ratios of the steps before it, so the estimate has less variance than weighting
// whole episodes by one product.
func PDIS(data []transition.Transition, target Probabilities, opt SeqOptions) (Estimate, error) {
	return perDecision(data, target, opt, false)
}

// SelfNormalized is self-normalized importance sampling over episodes: the
// discounted return of every episode, weighted by the product of its importance
// ratios, divided by the sum of those weights. The estimate stays within the range
// of the returns and has less variance than PDIS, at the price of a small bias that
// shrinks with the number of episodes. The steps before the reward are not
// weighted separately; this is the episode-level form of the normalization.
func SelfNormalized(data []transition.Transition, target Probabilities, opt SeqOptions) (Estimate, error) {
	return perDecision(data, target, opt, true)
}

func perDecision(data []transition.Transition, target Probabilities, opt SeqOptions, normalized bool) (Estimate, error) {
	episodes, weights, err := seqPrepare(data, target, opt)
	if err != nil {
		return Estimate{}, err
	}
	gamma, _ := opt.gamma() // checked by seqPrepare
	recs := make([]record, len(episodes))
	for e, ep := range episodes {
		cum, disc, value, ret := 1.0, 1.0, 0.0, 0.0
		for s, t := range ep {
			cum *= weights[e].ratio[s]
			value += disc * cum * t.Reward
			ret += disc * t.Reward
			disc *= gamma
		}
		if normalized {
			recs[e] = record{num: ret * cum, den: cum, w: cum}
		} else {
			recs[e] = record{num: value, den: 1, w: cum}
		}
	}
	return summarize(recs, Options{Bootstrap: opt.Bootstrap, Seed: opt.Seed})
}

// SequentialDR estimates the value of target by the sequential doubly robust
// estimator. The model q is a fitted Q-function of the target policy (see
// [FQE]); each step corrects the model's error on the logged action by the
// importance ratio of that step. The estimate is unbiased when the logged
// probabilities are right, whatever the model is; a good model lowers the variance.
func SequentialDR(data []transition.Transition, target Probabilities, q QFunc, opt SeqOptions) (Estimate, error) {
	if q == nil {
		return Estimate{}, errors.New("ope: SequentialDR needs a Q-function; fit one with FQE, or use PDIS, which needs no model")
	}
	episodes, weights, err := seqPrepare(data, target, opt)
	if err != nil {
		return Estimate{}, err
	}
	gamma, _ := opt.gamma()
	recs := make([]record, len(episodes))
	for e, ep := range episodes {
		// backwards: V_t = V̂(s_t) + ρ_t (r_t + γ V_{t+1} − Q̂(s_t, a_t)), V_T = 0
		next := 0.0
		for s := len(ep) - 1; s >= 0; s-- {
			t := ep[s]
			pi := target(t.State)
			qs, err := q(t.State)
			if err != nil {
				return Estimate{}, fmt.Errorf("ope: Q-function at episode %d step %d: %w", e, s, err)
			}
			if len(qs) != len(pi) {
				return Estimate{}, fmt.Errorf("ope: Q-function returns %d values, the target policy %d probabilities; they must cover the same actions", len(qs), len(pi))
			}
			a, _ := actionOf(t, len(pi)) // checked by seqPrepare
			vhat := 0.0
			for k, p := range pi {
				vhat += p * qs[k]
			}
			next = vhat + weights[e].ratio[s]*(t.Reward+gamma*next-qs[a])
		}
		cum := 1.0
		for _, r := range weights[e].ratio {
			cum *= r
		}
		recs[e] = record{num: next, den: 1, w: cum}
	}
	return summarize(recs, Options{Bootstrap: opt.Bootstrap, Seed: opt.Seed})
}

// DirectMethod estimates the value of target from its Q-function alone: the mean,
// over the episodes, of the value of the target policy in the first state of each
// episode. It needs no importance weights and so no overlap, but it is only as
// good as the model.
func DirectMethod(data []transition.Transition, target Probabilities, q QFunc, opt SeqOptions) (Estimate, error) {
	if q == nil {
		return Estimate{}, errors.New("ope: DirectMethod needs a Q-function; fit one with FQE")
	}
	episodes, _, err := seqPrepare(data, target, opt)
	if err != nil {
		return Estimate{}, err
	}
	recs := make([]record, len(episodes))
	for e, ep := range episodes {
		s0 := ep[0].State
		pi := target(s0)
		qs, err := q(s0)
		if err != nil {
			return Estimate{}, fmt.Errorf("ope: Q-function at the start of episode %d: %w", e, err)
		}
		if len(qs) != len(pi) {
			return Estimate{}, fmt.Errorf("ope: Q-function returns %d values, the target policy %d probabilities; they must cover the same actions", len(qs), len(pi))
		}
		v := 0.0
		for k, p := range pi {
			v += p * qs[k]
		}
		recs[e] = record{num: v, den: 1, w: 1}
	}
	return summarize(recs, Options{Bootstrap: opt.Bootstrap, Seed: opt.Seed})
}

// FQEConfig controls fitted Q evaluation.
type FQEConfig struct {
	// Gamma is the discount, in (0, 1]. Zero selects 1.
	Gamma float64
	// Hidden are the hidden layer sizes. Nil selects one layer of 32 units.
	Hidden []int
	// Iterations is the number of fitted value iterations. Zero selects 20.
	Iterations int
	// Epochs is the number of passes over the log in each iteration. Zero selects 5.
	Epochs int
	// BatchSize is the mini-batch size. Zero selects 64.
	BatchSize int
	// LearningRate of the Adam optimizer. Zero selects 0.001.
	LearningRate float64
	// Seed makes the initialization and the shuffling reproducible.
	Seed uint64
}

// FQE fits the Q-function of target on the logged episodes: starting from a
// network, each iteration regresses Q(s, a) on r + γ Σ_a' π(a'|s') Q_prev(s', a')
// over the log, with the terminal states valued at zero. After enough iterations
// the function is the value of the target policy on the logged states. It stops
// with the context's error when ctx is cancelled.
func FQE(ctx context.Context, data []transition.Transition, target Probabilities, cfg FQEConfig) (QFunc, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if target == nil {
		return nil, errors.New("ope: FQE needs a target policy; pass the policy to evaluate")
	}
	if len(data) == 0 {
		return nil, errors.New("ope: FQE needs data; pass the logged transitions")
	}
	actions := len(target(data[0].State))
	if actions == 0 {
		return nil, errors.New("ope: target policy returned no probabilities; it must return one per action")
	}
	obs := len(data[0].State)
	for i, t := range data {
		if len(t.State) != obs || len(t.NextState) != obs {
			return nil, fmt.Errorf("ope: record %d: states have %d and %d elements, the first record %d; all states must have the same size", i, len(t.State), len(t.NextState), obs)
		}
		if err := checkFinite(t); err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
		if _, err := actionOf(t, actions); err != nil {
			return nil, fmt.Errorf("ope: record %d: %w", i, err)
		}
	}

	rng := rand.New(rand.NewPCG(cfg.Seed, 0x46514513))
	net, err := nn.New(nn.Config{
		Inputs: obs, Hidden: cfg.Hidden, Outputs: actions,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rng,
	})
	if err != nil {
		return nil, fmt.Errorf("ope: FQE network: %w", err)
	}
	step := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, Rand: rng}
	targets := make([]float64, len(data))
	for it := 0; it < cfg.Iterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		prev := net.Clone()
		for i, t := range data {
			if t.Done {
				targets[i] = t.Reward
				continue
			}
			qn, err := prev.Predict(t.NextState)
			if err != nil {
				return nil, fmt.Errorf("ope: FQE: %w", err)
			}
			pi := target(t.NextState)
			v := 0.0
			for k, p := range pi {
				v += p * qn[k]
			}
			targets[i] = t.Reward + cfg.Gamma*v
		}
		for epoch := 0; epoch < cfg.Epochs; epoch++ {
			order := rng.Perm(len(data))
			for lo := 0; lo < len(order); lo += cfg.BatchSize {
				hi := min(lo+cfg.BatchSize, len(order))
				batch := order[lo:hi]
				xs := make([][]float64, len(batch))
				for k, idx := range batch {
					xs[k] = data[idx].State
				}
				grad := func(k int, y, dz []float64) float64 {
					idx := batch[k]
					a := int(data[idx].Action[0])
					d := y[a] - targets[idx]
					dz[a] = d
					return 0.5 * d * d
				}
				if _, err := net.TrainBatchGradient(xs, grad, step); err != nil {
					return nil, fmt.Errorf("ope: FQE training in iteration %d: %w", it, err)
				}
			}
		}
	}
	return func(state []float64) ([]float64, error) {
		return net.Predict(state)
	}, nil
}

func (c FQEConfig) withDefaults() (FQEConfig, error) {
	if c.Gamma == 0 {
		c.Gamma = 1
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, fmt.Errorf("ope: FQE Gamma must be in (0, 1], got %v; use 1 for undiscounted returns", c.Gamma)
	}
	if c.Hidden == nil {
		c.Hidden = []int{32}
	}
	if c.Iterations == 0 {
		c.Iterations = 20
	}
	if c.Epochs == 0 {
		c.Epochs = 5
	}
	if c.BatchSize == 0 {
		c.BatchSize = 64
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	switch {
	case c.Iterations < 1:
		return c, fmt.Errorf("ope: FQE needs at least one iteration, got %d", c.Iterations)
	case c.Epochs < 1:
		return c, fmt.Errorf("ope: FQE needs at least one epoch, got %d", c.Epochs)
	case c.BatchSize < 1:
		return c, fmt.Errorf("ope: FQE batch size must be positive, got %d", c.BatchSize)
	case !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0):
		return c, fmt.Errorf("ope: FQE learning rate must be positive and finite, got %v", c.LearningRate)
	}
	return c, nil
}
