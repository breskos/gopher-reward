package pg

import (
	"errors"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/infer"
	lag "github.com/breskos/gopher-reward/internal/lagrange"
	"github.com/breskos/gopher-reward/rollout"
)

// Constraint asks the policy to keep the mean cost per episode at or below Limit
// while it maximizes the reward (Lagrangian PPO, A2C or TRPO). The cost is a second signal the
// environment reports per step (see [env.WithCost]). A penalty in the reward
// trades the two off with a fixed weight; the constraint learns the weight, a
// Lagrange multiplier that grows while the cost is above the limit and shrinks
// while it is below.
//
// The policy is trained on the advantage (A_reward − λ·A_cost) / (1 + λ), where
// A_cost comes from a second critic that predicts the discounted cost.
//
// After each rollout a PID controller sets λ from the mean episode cost of the
// rollout. With KP and KD at zero (the default) it is plain dual ascent: λ moves
// by LearningRate·(mean episode cost − Limit) and stays at zero or more. A
// proportional gain makes λ react to the current excess at once and fall back
// when the cost is below the limit, which damps the overshoot of plain dual
// ascent; KP, KD and Smoothing read an exponential average of the rollout costs.
type Constraint struct {
	// Limit is the largest mean cost per episode the policy may have. It must be
	// finite and not negative.
	Limit float64
	// LearningRate is the integral gain: the step of dual ascent per rollout.
	// Default 0.01 when KP is zero as well.
	LearningRate float64
	// KP is the proportional gain on the averaged excess cost. Default 0.
	KP float64
	// KD is the derivative gain on a rise of the averaged cost. Default 0.
	KD float64
	// Smoothing is the weight of the old value in the exponential average of the
	// rollout costs that KP and KD read, in [0, 1). Default 0 (the last rollout).
	Smoothing float64
}

func (c Constraint) withDefaults() (Constraint, error) {
	if c.LearningRate == 0 && c.KP == 0 {
		c.LearningRate = 0.01
	}
	if err := c.controller().Validate("pg: Constraint"); err != nil {
		return c, err
	}
	return c, nil
}

// controller returns the multiplier's controller.
func (c Constraint) controller() lag.Controller {
	return lag.Controller{Limit: c.Limit, KI: c.LearningRate, KP: c.KP, KD: c.KD, Smoothing: c.Smoothing}
}

// lagrange holds the state of a constraint during a run: the multiplier, the
// cost critic and its optimizer, the cost rollout, and the cost of the episode
// in progress and of the episodes that finished in this rollout.
type lagrange struct {
	cfg         Constraint
	lambda      float64
	state       lag.State // the controller's memory; state.Lambda equals lambda
	episodeCost float64
	critic      *nn.Network
	step        nn.Step
	buf         rollout.Buffer
	targets     []float64 // the cost returns of the rollout, set by combine
	finished    []float64 // the cost of each episode that finished in this rollout
}

// newLagrange returns the state of a constraint with a new cost critic. The
// environment must report a cost; that is checked by the caller.
func newLagrange(c Constraint, critic *nn.Network, step nn.Step) *lagrange {
	return &lagrange{cfg: c, critic: critic, step: step}
}

// value returns the cost critic's prediction for obs. It reads the value before
// the next prediction reuses the cache.
func (l *lagrange) value(pred *infer.Cache, obs []float64) (float64, error) {
	out, err := pred.Predict(l.critic, obs)
	if err != nil {
		return 0, err
	}
	return out[0], nil
}

// add records one step of the rollout with its cost, the cost critic's value of
// the step and of the next observation.
func (l *lagrange) add(s rollout.Step, cost, value, next float64, done bool) error {
	s.Reward, s.Value, s.NextValue = cost, value, next
	if err := l.buf.Add(s); err != nil {
		return err
	}
	l.episodeCost += cost
	if done {
		l.finished = append(l.finished, l.episodeCost)
		l.episodeCost = 0
	}
	return nil
}

// reset starts a rollout: the steps are emptied, the finished episodes are kept
// until the multiplier has used them in dual.
func (l *lagrange) reset() {
	l.buf.Reset()
}

// fit trains the cost critic on the rollout's observations and cost returns for
// epochs passes over minibatches in random order.
func (l *lagrange) fit(epochs, miniBatch int, rng *rand.Rand) error {
	return fitValues(l.critic, l.step, l.buf.Steps(), l.targets, epochs, miniBatch, rng)
}

// fitValues trains critic on the observations of steps and the returns in
// targets for epochs passes over minibatches in random order.
func fitValues(critic *nn.Network, step nn.Step, steps []rollout.Step, targets []float64, epochs, miniBatch int, rng *rand.Rand) error {
	n := len(steps)
	xs := make([][]float64, n)
	ys := make([][]float64, n)
	for i, s := range steps {
		xs[i] = s.Obs
		ys[i] = []float64{targets[i]}
	}
	for range epochs {
		perm := rng.Perm(n)
		for start := 0; start < n; start += miniBatch {
			end := min(start+miniBatch, n)
			mbX := make([][]float64, 0, end-start)
			mbY := make([][]float64, 0, end-start)
			for _, k := range perm[start:end] {
				mbX = append(mbX, xs[k])
				mbY = append(mbY, ys[k])
			}
			if _, err := critic.TrainBatchWith(mbX, mbY, step); err != nil {
				return err
			}
		}
	}
	return nil
}

// dual moves the multiplier by the mean cost of the episodes that finished in
// this rollout, and returns that mean (NaN when no episode finished). The
// multiplier stays at zero or more.
func (l *lagrange) dual() float64 {
	m := mean(l.finished)
	if len(l.finished) > 0 {
		l.state = l.cfg.controller().Step(l.state, m)
		l.lambda = l.state.Lambda
	}
	l.finished = l.finished[:0]
	return m
}

// costSet holds the constraints of a run, one per cost: Config.Constraint is a
// set of one, Config.Constraints a set of several. The policy is trained on
// (A_reward − Σ λ_k·A_cost,k) / (1 + Σ λ_k), each multiplier set by its own
// controller from its own cost.
type costSet struct {
	terms []*lagrange
	last  func() []float64 // the costs of the last step
}

func (s *costSet) reset() {
	for _, l := range s.terms {
		l.reset()
	}
}

// values returns every cost critic's prediction for obs.
func (s *costSet) values(pred *infer.Cache, obs []float64) ([]float64, error) {
	out := make([]float64, len(s.terms))
	for k, l := range s.terms {
		v, err := l.value(pred, obs)
		if err != nil {
			return nil, err
		}
		out[k] = v
	}
	return out, nil
}

// add records one step of the rollout for every cost. nexts is nil after a
// terminal step, whose next costs are zero.
func (s *costSet) add(st rollout.Step, costs, values, nexts []float64, done bool) error {
	for k, l := range s.terms {
		next := 0.0
		if nexts != nil {
			next = nexts[k]
		}
		if err := l.add(st, costs[k], values[k], next, done); err != nil {
			return err
		}
	}
	return nil
}

// combine replaces the advantages of the reward by the constrained advantages
// and keeps the cost returns for the critics. With one cost it is
// (A_reward − λ·A_cost) / (1 + λ).
func (s *costSet) combine(gamma, lambda float64, adv []float64) error {
	costAdv := make([][]float64, len(s.terms))
	total := 0.0
	for k, l := range s.terms {
		c, err := l.buf.GAE(gamma, lambda)
		if err != nil {
			return err
		}
		if len(c.Advantage) != len(adv) {
			return errors.New("pg: the cost and reward rollouts differ in length")
		}
		costAdv[k] = c.Advantage
		l.targets = c.Return
		total += l.lambda
	}
	for i := range adv {
		a := adv[i]
		for k, l := range s.terms {
			a -= l.lambda * costAdv[k][i]
		}
		adv[i] = a / (1 + total)
	}
	return nil
}

// fit trains every cost critic, in the order of the costs.
func (s *costSet) fit(epochs, miniBatch int, rng *rand.Rand) error {
	for _, l := range s.terms {
		if err := l.fit(epochs, miniBatch, rng); err != nil {
			return err
		}
	}
	return nil
}

// dual moves every multiplier and returns the mean episode cost of each (NaN
// when no episode finished).
func (s *costSet) dual() []float64 {
	out := make([]float64, len(s.terms))
	for k, l := range s.terms {
		out[k] = l.dual()
	}
	return out
}

// lambdas returns the multipliers.
func (s *costSet) lambdas() []float64 {
	out := make([]float64, len(s.terms))
	for k, l := range s.terms {
		out[k] = l.lambda
	}
	return out
}

// constraints returns the constraints of the configuration: Constraint as one,
// or Constraints; nil without either.
func (c Config) constraints() []Constraint {
	if c.Constraint != nil {
		return []Constraint{*c.Constraint}
	}
	return c.Constraints
}
