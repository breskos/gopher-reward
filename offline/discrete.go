package offline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Algorithms of TrainDiscrete.
const (
	CQL = "cql" // conservative Q-learning: penalizes the values of actions the log does not show
	IQL = "iql" // implicit Q-learning: expectile values and advantage-weighted policy
	BCQ = "bcq" // batch-constrained Q-learning: maximizes over the actions the log makes likely
)

// DiscreteConfig configures TrainDiscrete. Zero fields take the defaults below.
type DiscreteConfig struct {
	// Algorithm is CQL (default), IQL or BCQ.
	Algorithm string
	// Hidden holds the neurons of each hidden layer, ReLU. Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// LearningRate is the Adam step size. Default 1e-3.
	LearningRate float64
	// BatchSize is the number of transitions per step. Default 128.
	BatchSize int
	// TotalSteps is the number of gradient steps. Default 20,000.
	TotalSteps int
	// TargetEvery copies the online values into the target every this many steps.
	// Default 200.
	TargetEvery int
	// CQLAlpha weighs the conservative penalty. Default 1. Used by CQL.
	CQLAlpha float64
	// Expectile is the expectile of the value function, in (0.5, 1). Default 0.7.
	// Used by IQL.
	Expectile float64
	// Temperature is the inverse temperature of the advantage weights. Default 3.
	// Used by IQL.
	Temperature float64
	// BCQThreshold keeps the actions whose probability under the behaviour policy
	// is at least this share of the most probable one. Default 0.3. Used by BCQ.
	BCQThreshold float64
	// Seed drives the initialization and the sampling.
	Seed uint64
	// Progress, when not nil, is called every ReportEvery gradient steps and
	// after the last.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// gradient steps and passes it to OnCheckpoint. ResumeDiscrete continues the run.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

// DiscreteResult holds a learned discrete policy.
type DiscreteResult struct {
	// Q maps an observation to the value of every action. For IQL it is the value
	// network the advantages come from; for BCQ it is restricted at decision time.
	Q   *nn.Network
	act func(obs []float64) []float64
	// Steps is the number of gradient steps made.
	Steps int
}

// Policy returns the policy to deploy, in the form eval.Run takes: the chosen
// action as a one-element slice.
func (r *DiscreteResult) Policy() eval.Policy { return r.act }

// TrainDiscrete learns a policy for discrete actions from the log alone. Every
// algorithm returns a policy; the chosen one is named in the config.
func TrainDiscrete(ctx context.Context, data []transition.Transition, n int, cfg DiscreteConfig) (*DiscreteResult, error) {
	return trainDiscrete(ctx, data, n, cfg, nil)
}

// ResumeDiscrete continues the run of the checkpoint on the same log with the
// same configuration, and gives the same result as a run that was never
// interrupted. A BCQ run fits its behaviour model again first; that fit is a
// pure function of the seed.
func ResumeDiscrete(ctx context.Context, data []transition.Transition, n int, cfg DiscreteConfig, from *Checkpoint) (*DiscreteResult, error) {
	if from == nil {
		return nil, errors.New("offline: a resume needs a checkpoint; use TrainDiscrete to start a run")
	}
	return trainDiscrete(ctx, data, n, cfg, from)
}

func trainDiscrete(ctx context.Context, data []transition.Transition, n int, cfg DiscreteConfig, from *Checkpoint) (*DiscreteResult, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	d, err := checkDiscrete(data, n)
	if err != nil {
		return nil, err
	}
	src := rand.NewPCG(cfg.Seed, 11)
	rng := rand.New(src)
	start := func(kind string, nets []*nn.Network, steps []*nn.Step) (*session, error) {
		return newSession(kind, cfg.TotalSteps, cfg.Progress, cfg.CheckpointEvery, cfg.OnCheckpoint, src, from, nets, steps, nil)
	}
	switch cfg.Algorithm {
	case CQL:
		return trainCQL(ctx, data, d, n, cfg, rng, start)
	case IQL:
		return trainIQL(ctx, data, d, n, cfg, rng, start)
	default:
		return trainBCQ(ctx, data, n, cfg, rng, start)
	}
}

// starter returns the session of a learner with its networks and steps.
type starter func(kind string, nets []*nn.Network, steps []*nn.Step) (*session, error)

// tdTargets returns the targets of the batch: the reward, plus the discounted
// value of the next state from next (which maps a state to its value estimate)
// unless the episode terminated.
func tdTargets(data []transition.Transition, idx []int, gamma float64, next func(st []float64) float64) []float64 {
	ys := make([]float64, len(idx))
	for k, i := range idx {
		t := data[i]
		ys[k] = t.Reward
		if t.Done {
			continue
		}
		ys[k] += gamma * next(t.NextState)
	}
	return ys
}

// trainCQL minimizes the squared TD error on the logged action plus
// α·(logsumexp of the values over all actions − the value of the logged action),
// which pushes down the values of the actions the log does not show.
func trainCQL(ctx context.Context, data []transition.Transition, d, n int, cfg DiscreteConfig, rng *rand.Rand, start starter) (*DiscreteResult, error) {
	q, err := newNet(d, cfg.Hidden, n, rng)
	if err != nil {
		return nil, err
	}
	target := q.Clone()
	step := stepOf(cfg, rng)
	alpha := cfg.CQLAlpha
	ses, err := start("cql", []*nn.Network{q, target}, []*nn.Step{&step})
	if err != nil {
		return nil, err
	}
	for s := range ses.each() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx := batch(rng, len(data), cfg.BatchSize)
		ys := tdTargets(data, idx, cfg.Gamma, func(st []float64) float64 {
			qn, err := target.Predict(st)
			must.OK(err) // the states of the log have the size of the network
			return maxOf(qn)
		})
		xs, acts := gather(data, idx)
		grad := func(k int, y, dz []float64) float64 {
			a := acts[k]
			e := y[a] - ys[k]
			p := softmax(y)
			for b := range dz {
				dz[b] = alpha * p[b]
			}
			dz[a] += e - alpha
			return 0.5*e*e + alpha*(logSumExp(y)-y[a])
		}
		if _, err := q.TrainBatchGradient(xs, grad, step); err != nil {
			return nil, fmt.Errorf("offline: cql: %w", err)
		}
		if (s+1)%cfg.TargetEvery == 0 {
			must.OK(copyInto(target, q)) // the same shape: target is a clone of q
		}
	}
	if ses.err != nil {
		return nil, ses.err
	}
	return &DiscreteResult{Q: q, act: greedyPolicy(q), Steps: cfg.TotalSteps}, nil
}

// trainIQL fits three networks on the log: a value V(s) by expectile regression
// on the target values of the logged actions, an action value Q(s,a) by the TD
// error towards r + γV(s'), and a policy by advantage-weighted maximum likelihood
// with weights exp(β(Q − V)), capped at 100 (Kostrikov et al., 2022).
func trainIQL(ctx context.Context, data []transition.Transition, d, n int, cfg DiscreteConfig, rng *rand.Rand, start starter) (*DiscreteResult, error) {
	q, err := newNet(d, cfg.Hidden, n, rng)
	if err != nil {
		return nil, err
	}
	qt := q.Clone()
	v, err := newNet(d, cfg.Hidden, 1, rng) // q accepted the same hidden layers
	must.OK(err)
	pi, err := newNet(d, cfg.Hidden, n, rng) // the shape of q
	must.OK(err)
	stepQ, stepV, stepPi := stepOf(cfg, rng), stepOf(cfg, rng), stepOf(cfg, rng)
	tau := cfg.Expectile
	ses, err := start("iql", []*nn.Network{q, qt, v, pi}, []*nn.Step{&stepQ, &stepV, &stepPi})
	if err != nil {
		return nil, err
	}
	for s := range ses.each() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx := batch(rng, len(data), cfg.BatchSize)
		xs, acts := gather(data, idx)

		// V: the expectile of the target values of the logged actions.
		qTarget := make([]float64, len(idx))
		for k := range idx {
			qs, err := qt.Predict(xs[k])
			must.OK(err)
			qTarget[k] = qs[acts[k]]
		}
		vGrad := func(k int, y, dz []float64) float64 {
			u := qTarget[k] - y[0]
			w := tau
			if u < 0 {
				w = 1 - tau
			}
			dz[0] = -2 * w * u
			return w * u * u
		}
		if _, err := v.TrainBatchGradient(xs, vGrad, stepV); err != nil {
			return nil, fmt.Errorf("offline: iql value: %w", err)
		}

		// Q: the TD error towards the value of the next state.
		ys := tdTargets(data, idx, cfg.Gamma, func(st []float64) float64 {
			vs, err := v.Predict(st)
			must.OK(err)
			return vs[0]
		})
		qGrad := func(k int, y, dz []float64) float64 {
			e := y[acts[k]] - ys[k]
			dz[acts[k]] = e
			return 0.5 * e * e
		}
		if _, err := q.TrainBatchGradient(xs, qGrad, stepQ); err != nil {
			return nil, fmt.Errorf("offline: iql q: %w", err)
		}
		if (s+1)%cfg.TargetEvery == 0 {
			must.OK(copyInto(qt, q)) // the same shape: qt is a clone of q
		}

		// Policy: maximum likelihood of the logged actions, weighted by their advantage.
		weights := make([]float64, len(idx))
		for k := range idx {
			vs, err := v.Predict(xs[k])
			must.OK(err)
			weights[k] = math.Min(math.Exp(cfg.Temperature*(qTarget[k]-vs[0])), 100)
		}
		piGrad := func(k int, y, dz []float64) float64 {
			p := softmax(y)
			w := weights[k]
			for b := range dz {
				dz[b] = w * p[b]
			}
			dz[acts[k]] -= w
			return -w * logOf(p[acts[k]])
		}
		if _, err := pi.TrainBatchGradient(xs, piGrad, stepPi); err != nil {
			return nil, fmt.Errorf("offline: iql policy: %w", err)
		}
	}
	if ses.err != nil {
		return nil, ses.err
	}
	return &DiscreteResult{Q: q, act: greedyPolicy(pi), Steps: cfg.TotalSteps}, nil
}

// trainBCQ fits a behaviour model to the log and maximizes the values only over
// the actions it makes plausible: those whose probability is at least the
// threshold share of the most probable one. Decisions are restricted in the same
// way (Fujimoto et al., 2019).
func trainBCQ(ctx context.Context, data []transition.Transition, n int, cfg DiscreteConfig, rng *rand.Rand, start starter) (*DiscreteResult, error) {
	actions, err := space.NewDiscrete(n) // n >= 2 was checked by TrainDiscrete
	must.OK(err)
	bc, err := BehaviourCloning(ctx, data, actions, BCConfig{
		Hidden: cfg.Hidden, TotalSteps: cfg.TotalSteps, BatchSize: cfg.BatchSize, LearningRate: cfg.LearningRate, Seed: cfg.Seed + 1,
	})
	if err != nil {
		return nil, err
	}
	d := len(data[0].State)
	q, err := newNet(d, cfg.Hidden, n, rng) // behaviour cloning built the same shape
	must.OK(err)
	target := q.Clone()
	step := stepOf(cfg, rng)
	ses, err := start("bcq", []*nn.Network{q, target}, []*nn.Step{&step})
	if err != nil {
		return nil, err
	}
	for s := range ses.each() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx := batch(rng, len(data), cfg.BatchSize)
		ys := tdTargets(data, idx, cfg.Gamma, func(st []float64) float64 {
			qn, err := target.Predict(st)
			must.OK(err)
			probs, err := bc.Probs(st)
			must.OK(err)
			best := math.Inf(-1)
			for a := range qn {
				if allowed(probs, a, cfg.BCQThreshold) {
					best = math.Max(best, qn[a])
				}
			}
			return best
		})
		xs, acts := gather(data, idx)
		grad := func(k int, y, dz []float64) float64 {
			e := y[acts[k]] - ys[k]
			dz[acts[k]] = e
			return 0.5 * e * e
		}
		if _, err := q.TrainBatchGradient(xs, grad, step); err != nil {
			return nil, fmt.Errorf("offline: bcq: %w", err)
		}
		if (s+1)%cfg.TargetEvery == 0 {
			must.OK(copyInto(target, q)) // the same shape: target is a clone of q
		}
	}
	policy := func(obs []float64) []float64 {
		qs, err := q.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		probs, err := bc.Probs(obs)
		must.OK(err) // the same size as q, which accepted obs
		best, bestQ := -1, math.Inf(-1)
		for a := range qs {
			if allowed(probs, a, cfg.BCQThreshold) && qs[a] > bestQ {
				best, bestQ = a, qs[a]
			}
		}
		return []float64{float64(best)}
	}
	if ses.err != nil {
		return nil, ses.err
	}
	return &DiscreteResult{Q: q, act: policy, Steps: cfg.TotalSteps}, nil
}

// allowed reports whether action a is plausible under the behaviour probabilities.
func allowed(probs []float64, a int, threshold float64) bool {
	top := 0.0
	for _, p := range probs {
		top = math.Max(top, p)
	}
	return probs[a] >= threshold*top
}

func greedyPolicy(q *nn.Network) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		qs, err := q.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		return []float64{float64(argmax(qs))}
	}
}

// gather returns the states and the logged actions of a batch.
func gather(data []transition.Transition, idx []int) ([][]float64, []int) {
	xs := make([][]float64, len(idx))
	acts := make([]int, len(idx))
	for k, i := range idx {
		xs[k] = data[i].State
		acts[k] = int(data[i].Action[0])
	}
	return xs, acts
}

func stepOf(cfg DiscreteConfig, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: 10, Rand: rng}
}

func (c DiscreteConfig) withDefaults() (DiscreteConfig, error) {
	if c.Algorithm == "" {
		c.Algorithm = CQL
	}
	if c.Algorithm != CQL && c.Algorithm != IQL && c.Algorithm != BCQ {
		return c, fmt.Errorf("offline: unknown algorithm %q, want cql, iql or bcq; there is no default, set Algorithm explicitly", c.Algorithm)
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	defaultFloat(&c.Gamma, 0.99)
	defaultFloat(&c.LearningRate, 1e-3)
	defaultInt(&c.BatchSize, 128)
	defaultInt(&c.TotalSteps, 20_000)
	defaultInt(&c.TargetEvery, 200)
	if err := checkCheckpoints(c.CheckpointEvery, c.OnCheckpoint); err != nil {
		return c, err
	}
	defaultFloat(&c.CQLAlpha, 1)
	defaultFloat(&c.Expectile, 0.7)
	defaultFloat(&c.Temperature, 3)
	defaultFloat(&c.BCQThreshold, 0.3)
	if !(c.Gamma > 0 && c.Gamma <= 1) || !(c.LearningRate > 0) || c.BatchSize < 1 || c.TotalSteps < 1 || c.TargetEvery < 1 {
		return c, errors.New("offline: Gamma must be in (0, 1], and LearningRate, BatchSize, TotalSteps and TargetEvery positive; Gamma 0.99 is a common choice")
	}
	if !(c.Expectile > 0.5 && c.Expectile < 1) {
		return c, errors.New("offline: Expectile must be in (0.5, 1); 0.7 is the usual IQL value, and 0.5 would be plain behaviour cloning")
	}
	if c.CQLAlpha < 0 || c.Temperature < 0 || c.BCQThreshold < 0 || c.BCQThreshold > 1 {
		return c, errors.New("offline: CQLAlpha and Temperature must not be negative, and BCQThreshold must be in [0, 1]; the threshold is the share of the best action's probability an action needs")
	}
	return c, nil
}

func maxOf(v []float64) float64 {
	m := math.Inf(-1)
	for _, x := range v {
		m = math.Max(m, x)
	}
	return m
}

func logSumExp(v []float64) float64 {
	m := maxOf(v)
	var s float64
	for _, x := range v {
		s += math.Exp(x - m)
	}
	return m + math.Log(s)
}

func logOf(p float64) float64 {
	return math.Log(math.Max(p, 1e-12))
}
