// Package agent runs a bandit policy in production. It serves decisions that
// are identified by an event ID, learns from the reward that arrives later
// under that ID, detects when the reward process changes, and replaces the
// serving policy only when a retrained candidate is better on held-out data.
//
// Decisions and rewards are linked by event ID, so a reward can arrive long
// after the decision. The live policy learns from every reward as it arrives.
// Retraining runs on a snapshot of the logged events outside the lock, so
// decisions keep being served while a candidate is fitted.
package agent

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"

	"github.com/breskos/gopher-learn/drift"
	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// ErrUnknownEvent is returned for a reward whose event ID is unknown or already rewarded.
var ErrUnknownEvent = errors.New("agent: unknown or already rewarded event; each event takes exactly one reward, and the event id must come from Act")

// ErrNotEnough is returned by Retrain when too few events are logged.
var ErrNotEnough = errors.New("agent: not enough events to retrain; wait for MinEvents rewarded events")

// ErrNoReward is returned by Outcome when the agent has no reward function.
var ErrNoReward = errors.New("agent: Outcome needs Config.Reward, a function that turns an outcome into a reward")

// Config configures an agent.
type Config struct {
	// Actions is the number of actions; required.
	Actions int
	// Dim is the number of features of a context; required.
	Dim int
	// Epsilon is the exploration rate of the default learner. Default 0.1.
	Epsilon float64
	// New builds a learner for the given problem. Default: an ε-greedy learner
	// with Epsilon.
	New func(bandit.Config) (bandit.Learner, error)
	// LogSize is the number of events the agent keeps for retraining. Default 10,000.
	LogSize int
	// MinEvents is the number of events a retraining needs. Default 200.
	MinEvents int
	// Holdout is the share of the newest events used to judge a candidate. Default 0.3.
	Holdout float64
	// DriftDelta is the confidence of the ADWIN detector on rewards. Default 0.002.
	DriftDelta float64
	// Versions is the number of swapped-in versions kept for rollback. Default 5.
	Versions int
	// Reward turns the outcome the application observed into a number for
	// Outcome. Optional: without it, Outcome returns ErrNoReward.
	Reward reward.Reward
	// Expiry is how long a decision waits for its reward. A decision still
	// unrewarded after Expiry is logged with DefaultReward, so the policy learns
	// that silence was not a success. Zero keeps decisions until they are rewarded.
	Expiry time.Duration
	// DefaultReward is the reward of an expired decision.
	DefaultReward float64
	// MinProbability is the least probability any action gets when the agent
	// serves a decision, so exploration never stops and every action keeps
	// enough support for off-policy evaluation. The served probabilities are
	// (1−Actions·m)·p + m for the learner's probabilities p; it must be at most
	// 1/Actions. Zero serves the learner's probabilities as they are.
	MinProbability float64
	// Seed makes the learners reproducible.
	Seed uint64
}

// Decision is an action served to the application.
type Decision struct {
	// ID identifies the decision; pass it to Reward.
	ID string
	// Action is the action to take.
	Action int
	// Probability is the probability the serving policy gave the action.
	Probability float64
}

// Swap describes the outcome of a retraining.
type Swap struct {
	// Swapped reports that the candidate replaced the live policy.
	Swapped bool
	// Version is the live version after the retraining.
	Version int
	// Live and Candidate are the held-out estimates of both policies.
	Live, Candidate ope.Estimate
	// Drift reports that a change in rewards was detected since the last swap.
	Drift bool
	// Events is the number of events the candidate was fitted on.
	Events int
}

type pending struct {
	x       []float64
	action  int
	prob    float64
	created time.Time
}

type version struct {
	number int
	data   []transition.Transition // the events the policy was fitted on
}

// Agent serves decisions and learns from rewards. It is safe for concurrent use.
type Agent struct {
	cfg Config

	mu       sync.Mutex
	live     bandit.Learner
	number   int
	versions []version
	log      *transition.Log
	pending  map[string]pending
	nextID   uint64
	adwin    *drift.ADWIN
	now      func() time.Time
	src      *rand.PCG
	rng      *rand.Rand
	// sinceDrift counts the events logged since the last detected change, or
	// since the start. A retraining after a change uses only those events.
	sinceDrift int
	drifted    bool
	stats      Stats // counts since New, kept by Write and Read; Pending and Version are filled in by Stats
}

// Stats counts what the agent did since it was created. Write saves the counts
// and Read restores them (since v0.39), so the counters of a service that
// reloads its agent go on from where they were; an agent read from a state
// written before v0.39 starts at zero.
type Stats struct {
	// Decisions is the number of actions chosen by Act.
	Decisions uint64
	// Rewards is the number of rewards recorded by Reward and Outcome.
	Rewards uint64
	// Expired is the number of decisions rewarded with DefaultReward after Expiry.
	Expired uint64
	// Drifts is the number of changes the drift detector found in the rewards.
	Drifts uint64
	// Accepted and Rejected count the retrainings whose candidate was swapped in
	// and the ones whose candidate was kept out.
	Accepted, Rejected uint64
	// Rollbacks is the number of successful calls of Rollback.
	Rollbacks uint64
	// Pending is the number of decisions waiting for their reward.
	Pending int
	// Version is the number of the live policy.
	Version int
}

// Stats returns the counts of the agent and its current state.
func (a *Agent) Stats() Stats {
	a.mu.Lock()
	defer a.mu.Unlock()
	s := a.stats
	s.Pending, s.Version = len(a.pending), a.number
	return s
}

// New returns an agent serving the initial policy from cfg.New.
func New(cfg Config) (*Agent, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	live, err := cfg.New(bandit.Config{Actions: cfg.Actions, Dim: cfg.Dim, Seed: cfg.Seed})
	if err != nil {
		return nil, fmt.Errorf("agent: learner: %w", err)
	}
	log, err := transition.NewLog(cfg.LogSize)
	if err != nil {
		return nil, err
	}
	src := rand.NewPCG(cfg.Seed, 0x5eed0001)
	return &Agent{
		cfg:     cfg,
		live:    live,
		log:     log,
		pending: make(map[string]pending),
		adwin:   drift.NewADWIN(cfg.DriftDelta),
		now:     time.Now,
		src:     src,
		rng:     rand.New(src),
	}, nil
}

// Act chooses an action for the context x and returns it with an event ID.
// The reward for the decision is passed to Reward under that ID.
func (a *Agent) Act(x []float64) (Decision, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.expireLocked(); err != nil {
		return Decision{}, err
	}
	p, err := a.live.Probabilities(x)
	if err != nil {
		return Decision{}, err
	}
	q := floored(p, a.cfg.MinProbability)
	action := sample(a.rng, q)
	a.nextID++
	id := fmt.Sprintf("e%d", a.nextID)
	a.pending[id] = pending{x: append([]float64(nil), x...), action: action, prob: q[action], created: a.now()}
	a.stats.Decisions++
	return Decision{ID: id, Action: action, Probability: q[action]}, nil
}

// Reward records the reward of the decision with the event ID. It updates the
// live policy and the drift detector, and logs the event for retraining.
func (a *Agent) Reward(id string, r float64) error {
	if math.IsNaN(r) || math.IsInf(r, 0) {
		return errors.New("agent: reward must be finite; NaN and infinite rewards cannot be learned from")
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if err := a.expireLocked(); err != nil {
		return err
	}
	p, ok := a.pending[id]
	if !ok {
		return ErrUnknownEvent
	}
	delete(a.pending, id)
	if err := a.learnLocked(p, r); err != nil {
		return err
	}
	a.stats.Rewards++
	return nil
}

// Outcome records what the application observed for the decision with the
// event ID and turns it into a reward with Config.Reward. It is Reward for
// applications that report outcomes rather than numbers.
func (a *Agent) Outcome(id string, outcome map[string]float64) error {
	if a.cfg.Reward == nil {
		return ErrNoReward
	}
	a.mu.Lock()
	p, ok := a.pending[id]
	a.mu.Unlock()
	if !ok {
		return ErrUnknownEvent
	}
	r := a.cfg.Reward.Score(reward.Context{
		State:   p.x,
		Action:  []float64{float64(p.action)},
		Done:    true,
		Outcome: outcome,
	})
	return a.Reward(id, r)
}

// learnLocked applies one finished decision: the live policy learns, the event
// is logged for retraining, and the drift detector sees the reward. The caller
// holds the lock and has removed the decision from pending.
func (a *Agent) learnLocked(p pending, r float64) error {
	if err := a.live.Update(p.x, p.action, r); err != nil {
		return fmt.Errorf("agent: update: %w", err)
	}
	if err := a.log.Append(transition.Transition{
		State:       p.x,
		Action:      []float64{float64(p.action)},
		Reward:      r,
		NextState:   p.x,
		Done:        true,
		Probability: p.prob,
	}); err != nil {
		return fmt.Errorf("agent: log: %w", err)
	}
	a.sinceDrift++
	if a.adwin.Add(r) {
		a.drifted = true
		a.sinceDrift = 0
		a.stats.Drifts++
	}
	return nil
}

// expireLocked rewards with DefaultReward every decision that waited longer
// than Expiry. It scans the pending decisions, so its cost grows with them.
func (a *Agent) expireLocked() error {
	if a.cfg.Expiry <= 0 {
		return nil
	}
	now := a.now()
	for id, p := range a.pending {
		if now.Sub(p.created) < a.cfg.Expiry {
			continue
		}
		delete(a.pending, id)
		if err := a.learnLocked(p, a.cfg.DefaultReward); err != nil {
			return err
		}
		a.stats.Expired++
	}
	return nil
}

// Drifted reports whether a change in rewards was detected since the last swap.
func (a *Agent) Drifted() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.drifted
}

// Version returns the number of the live policy. It starts at 0 and increases
// with every swap.
func (a *Agent) Version() int {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.number
}

// Retrain fits a candidate on the logged events, judges it against the live
// policy on the newest events, and swaps it in when its conservative estimate
// beats the live policy's point estimate. The fitting runs without the lock.
func (a *Agent) Retrain(ctx context.Context) (Swap, error) {
	a.mu.Lock()
	data := a.window()
	drifted := a.drifted
	a.mu.Unlock()
	if len(data) < a.cfg.MinEvents {
		return Swap{}, ErrNotEnough
	}
	if err := ctx.Err(); err != nil {
		return Swap{}, err
	}

	split := len(data) - int(math.Ceil(float64(len(data))*a.cfg.Holdout))
	fit, held := data[:split], data[split:]
	cand, err := a.cfg.New(bandit.Config{Actions: a.cfg.Actions, Dim: a.cfg.Dim, Seed: a.cfg.Seed + uint64(a.number) + 1})
	if err != nil {
		return Swap{}, fmt.Errorf("agent: candidate: %w", err)
	}
	if err := replay(cand, fit); err != nil {
		return Swap{}, err
	}

	a.mu.Lock()
	defer a.mu.Unlock()
	opt := ope.Options{Bootstrap: 500, Seed: a.cfg.Seed}
	liveEst, err := ope.SNIPS(held, policyOf(a.live, a.cfg.MinProbability), opt)
	if err != nil {
		return Swap{}, fmt.Errorf("agent: judge live: %w", err)
	}
	candEst, err := ope.SNIPS(held, policyOf(cand, a.cfg.MinProbability), opt)
	if err != nil {
		return Swap{}, fmt.Errorf("agent: judge candidate: %w", err)
	}
	res := Swap{Live: liveEst, Candidate: candEst, Drift: drifted, Events: len(fit)}
	if candEst.Low > liveEst.Value {
		a.live = cand
		a.number++
		a.keepVersionLocked(version{number: a.number, data: fit})
		a.drifted = false
		res.Swapped = true
		a.stats.Accepted++
	} else {
		a.stats.Rejected++
	}
	res.Version = a.number
	return res, nil
}

// keepVersionLocked stores the version and forgets the oldest ones beyond
// Config.Versions. The caller holds the lock.
func (a *Agent) keepVersionLocked(v version) {
	a.versions = append(a.versions, v)
	if len(a.versions) > a.cfg.Versions {
		a.versions = a.versions[len(a.versions)-a.cfg.Versions:]
	}
}

// Rollback makes an earlier version live again. Its learner is fitted again
// from the events it was fitted on, so it does not carry online updates made
// after it was swapped in.
func (a *Agent) Rollback(number int) error {
	a.mu.Lock()
	var v *version
	for i := range a.versions {
		if a.versions[i].number == number {
			v = &a.versions[i]
		}
	}
	data := []transition.Transition(nil)
	if v != nil {
		data = v.data
	}
	a.mu.Unlock()
	if v == nil {
		return fmt.Errorf("agent: version %d is not kept; only the versions still in memory can be rolled back to", number)
	}
	l, err := a.cfg.New(bandit.Config{Actions: a.cfg.Actions, Dim: a.cfg.Dim, Seed: a.cfg.Seed + uint64(number) + 1})
	if err != nil {
		return fmt.Errorf("agent: rollback learner: %w", err)
	}
	if err := replay(l, data); err != nil {
		return err
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.live = l
	a.number = number
	a.stats.Rollbacks++
	return nil
}

// Run retrains every interval until ctx is done. A retraining that lacks
// events is skipped; the result of each retraining is passed to onSwap, which
// may be nil. Run returns when ctx is done.
func (a *Agent) Run(ctx context.Context, every time.Duration, onSwap func(Swap, error)) {
	t := time.NewTicker(every)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-t.C:
			s, err := a.Retrain(ctx)
			if errors.Is(err, ErrNotEnough) {
				continue
			}
			if onSwap != nil {
				onSwap(s, err)
			}
		}
	}
}

// window returns the events to fit on: all logged events, or only those since
// the last detected change. Callers hold the lock.
func (a *Agent) window() []transition.Transition {
	all := a.log.Snapshot()
	if a.drifted && a.sinceDrift < len(all) {
		return all[len(all)-a.sinceDrift:]
	}
	return all
}

// replay feeds the events to the learner in order.
func replay(l bandit.Learner, data []transition.Transition) error {
	for _, t := range data {
		if err := l.Update(t.State, int(t.Action[0]), t.Reward); err != nil {
			return fmt.Errorf("agent: replay: %w", err)
		}
	}
	return nil
}

// policyOf returns the policy a learner serves, with the floor m, as an OPE policy.
func policyOf(l bandit.Learner, m float64) ope.Probabilities {
	return func(x []float64) []float64 {
		p, err := l.Probabilities(x)
		if err != nil {
			return make([]float64, l.Actions())
		}
		return floored(p, m)
	}
}

// floored mixes the probabilities p with the uniform floor m: every action gets
// at least m, and the result still sums to one.
func floored(p []float64, m float64) []float64 {
	k := float64(len(p))
	q := make([]float64, len(p))
	for i := range p {
		q[i] = m + (1-k*m)*p[i]
	}
	return q
}

// sample draws an action with the probabilities q.
func sample(rng *rand.Rand, q []float64) int {
	return pick(q, rng.Float64())
}

// pick returns the first action whose cumulative probability exceeds u. If the
// probabilities add up to slightly less than one, the last action is taken.
func pick(q []float64, u float64) int {
	cum := 0.0
	for i, v := range q {
		cum += v
		if u < cum {
			return i
		}
	}
	return len(q) - 1
}

func (c Config) withDefaults() (Config, error) {
	if c.Actions < 1 || c.Dim < 1 {
		return c, errors.New("agent: Actions and Dim must be at least 1; Actions is the number of choices and Dim the number of context features")
	}
	if c.Epsilon == 0 {
		c.Epsilon = 0.1
	}
	if c.Epsilon < 0 || c.Epsilon > 1 {
		return c, errors.New("agent: Epsilon must be in [0, 1], the exploration rate; 0.1 is a common choice")
	}
	if c.New == nil {
		eps := c.Epsilon
		c.New = func(bc bandit.Config) (bandit.Learner, error) {
			return bandit.NewEpsilonGreedy(bc, eps)
		}
	}
	if c.LogSize == 0 {
		c.LogSize = 10_000
	}
	if c.MinEvents == 0 {
		c.MinEvents = 200
	}
	if c.Holdout == 0 {
		c.Holdout = 0.3
	}
	if !(c.Holdout > 0 && c.Holdout < 1) {
		return c, errors.New("agent: Holdout must be in (0, 1), the share of events kept to judge a candidate; 0.2 is a common choice")
	}
	if c.DriftDelta == 0 {
		c.DriftDelta = 0.002
	}
	if c.Versions == 0 {
		c.Versions = 5
	}
	if math.IsNaN(c.MinProbability) || c.MinProbability < 0 || c.MinProbability > 1/float64(c.Actions) {
		return c, fmt.Errorf("agent: MinProbability must be in [0, 1/%d], got %v; the floor cannot exceed the uniform probability of one action", c.Actions, c.MinProbability)
	}
	if c.LogSize < c.MinEvents {
		return c, errors.New("agent: LogSize must be at least MinEvents, so the log holds enough events to retrain")
	}
	return c, nil
}
