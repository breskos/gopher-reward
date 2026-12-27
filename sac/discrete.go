package sac

import (
	"context"
	"errors"
	"fmt"
	"github.com/breskos/gopher-reward/internal/must"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// DiscreteConfig configures TrainDiscrete. TotalSteps is required; zero fields take
// the defaults given below.
type DiscreteConfig struct {
	// TotalSteps is the number of environment steps; required.
	TotalSteps int
	// Hidden holds the neurons of each hidden layer of the actor and the critics.
	// Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Tau moves the target critics towards the critics after every update.
	// Default 0.005.
	Tau float64
	// LearningRate is the Adam step size. Default 1e-3.
	LearningRate float64
	// BufferSize is the number of transitions the replay buffer keeps. Default 100,000.
	BufferSize int
	// BatchSize is the number of transitions per update. Default 128.
	BatchSize int
	// Warmup is the number of steps with uniformly random allowed actions before
	// the policy acts and learns. Default 1000.
	Warmup int
	// Alpha fixes the entropy temperature. Zero learns it, starting at 1, so that
	// the policy's entropy approaches TargetEntropy.
	Alpha float64
	// TargetEntropy is the entropy the learned temperature aims for. Zero means
	// 0.98·log(number of actions), the discrete choice of Christodoulou (2019).
	TargetEntropy float64
	// MaxGradNorm clips the gradient norm of every update. Default 10.
	MaxGradNorm float64
	// ActionMask, when set, returns for an observation which actions are allowed.
	// The policy, the targets and the entropy are all restricted to them, so a
	// forbidden action is never played and gets no value. Nil allows every action.
	// Evaluate the trained actor with GreedyDiscrete and the same mask.
	ActionMask func(obs []float64) []bool
	// Seed drives the environment, the exploration, the initialization and the
	// sampling of the replay buffer.
	Seed uint64
	// Progress, when not nil, is called after every finished training
	// episode. It runs on the training goroutine; a slow callback slows the
	// run.
	Progress func(Episode)
}

// DiscreteResult is the outcome of TrainDiscrete.
type DiscreteResult struct {
	// Actor maps an observation to the probability of every action (a softmax).
	// Policy, or GreedyDiscrete, acts with it.
	Actor *nn.Network
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Updates is the number of gradient updates made.
	Updates int
	// Alpha is the final entropy temperature.
	Alpha float64

	mask func(obs []float64) []bool // DiscreteConfig.ActionMask, for Policy
}

// Policy returns the policy to deploy, in the form eval.Run takes: the most
// probable action of the actor, only among the allowed actions when the run
// had an ActionMask. It is GreedyDiscrete of the actor.
func (r *DiscreteResult) Policy() eval.Policy {
	return GreedyDiscrete(r.Actor, r.mask)
}

// TrainDiscrete learns a policy for a discrete action space with soft actor-critic
// (Christodoulou, 2019): a softmax policy, two critics that give one value per
// action, a replay buffer, target critics and a learned entropy temperature. The
// action mask, if any, restricts every distribution the update uses.
func TrainDiscrete(ctx context.Context, e env.Env, cfg DiscreteConfig) (*DiscreteResult, error) {
	if e == nil {
		return nil, errors.New("sac: TrainDiscrete needs an environment; pass the environment to learn in")
	}
	d, ok := e.ActionSpace().(space.Discrete)
	if !ok {
		return nil, fmt.Errorf("sac: TrainDiscrete needs a discrete action space, got %T; use Train for a Box", e.ActionSpace())
	}
	n := d.N()
	cfg, err := cfg.withDefaultsDiscrete(n)
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	envRng := rand.New(rand.NewPCG(cfg.Seed, 11))
	exploreRng := rand.New(rand.NewPCG(cfg.Seed, 33))
	batchRng := rand.New(rand.NewPCG(cfg.Seed, 44))
	var batchBuf []transition.Transition // reused by every update

	obs, err := e.Reset(envRng)
	if err != nil {
		return nil, fmt.Errorf("sac: reset: %w", err)
	}
	dl, err := newDiscreteLearner(cfg, len(obs), n, rand.New(rand.NewPCG(cfg.Seed, 22)))
	if err != nil {
		return nil, err
	}
	buffer, err := transition.NewLog(cfg.BufferSize)
	if err != nil {
		return nil, err
	}

	res := &DiscreteResult{mask: cfg.ActionMask}
	episode := 0.0
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		m, err := dl.allowed(obs)
		if err != nil {
			return res, err
		}
		var a int
		if res.Steps < cfg.Warmup {
			a = mask.Random(exploreRng, m, n)
		} else {
			p, err := dl.pred.Predict(dl.actor, obs)
			if err != nil {
				return res, fmt.Errorf("sac: act: %w", err)
			}
			a = sampleProbs(exploreRng, restrict(p, m))
		}

		st, err := e.Step([]float64{float64(a)})
		if err != nil {
			return res, fmt.Errorf("sac: step: %w", err)
		}
		res.Steps++
		episode += st.Reward
		if err := buffer.Append(transition.Transition{
			State: obs, Action: []float64{float64(a)}, Reward: st.Reward,
			NextState: st.Observation, Done: st.Terminated, Probability: 1,
		}); err != nil {
			return res, fmt.Errorf("sac: transition: %w", err)
		}
		if st.Done() {
			res.Returns = append(res.Returns, episode)
			if cfg.Progress != nil {
				cfg.Progress(Episode{Index: len(res.Returns), Steps: res.Steps, Return: episode})
			}
			episode = 0
			obs, err = e.Reset(envRng)
			if err != nil {
				return res, fmt.Errorf("sac: reset: %w", err)
			}
		} else {
			obs = st.Observation
		}

		if res.Steps < cfg.Warmup || buffer.Len() < cfg.BatchSize {
			continue
		}
		batch, err := buffer.SampleInto(batchRng, batchBuf, cfg.BatchSize)
		if err != nil {
			return res, fmt.Errorf("sac: sample: %w", err)
		}
		batchBuf = batch
		if err := dl.update(batch); err != nil {
			return res, err
		}
		res.Updates++
	}
	res.Actor = dl.actor
	res.Alpha = dl.alpha()
	return res, nil
}

// GreedyDiscrete returns the policy that plays the most probable allowed action of
// the actor, in the form eval.Run takes. A nil allowed function allows every
// action. It is the policy to evaluate after training.
func GreedyDiscrete(actor *nn.Network, allowed func(obs []float64) []bool) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		p, err := actor.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		var m []bool
		if allowed != nil {
			m = allowed(obs)
			if mask.Check(m, len(p)) != nil {
				return []float64{0}
			}
		}
		return []float64{float64(mask.Greedy(p, m))}
	}
}

// discreteLearner holds the networks and the temperature of a run.
type discreteLearner struct {
	cfg     DiscreteConfig
	n       int
	pred    *infer.Cache // single-observation predictions, without allocating
	actor   *nn.Network
	critics [2]*nn.Network
	targets [2]*nn.Network
	steps   [2]nn.Step
	actStep nn.Step
	logA    float64    // log of the temperature when it is learned
	adam    scalarAdam // optimizer of logA, from math.go
}

func newDiscreteLearner(cfg DiscreteConfig, inputs, n int, rng *rand.Rand) (*discreteLearner, error) {
	actor, err := nn.New(nn.Config{
		Inputs: inputs, Hidden: cfg.Hidden, Outputs: n,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Softmax, Rand: rng,
	})
	if err != nil {
		return nil, fmt.Errorf("sac: actor: %w", err)
	}
	dl := &discreteLearner{cfg: cfg, n: n, pred: infer.NewCache(), actor: actor}
	for i := range dl.critics {
		dl.critics[i], err = nn.New(nn.Config{
			Inputs: inputs, Hidden: cfg.Hidden, Outputs: n,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rng,
		})
		if err != nil {
			return nil, fmt.Errorf("sac: critic: %w", err)
		}
		dl.targets[i] = dl.critics[i].Clone()
		dl.steps[i] = newStepDiscrete(cfg, rng)
	}
	dl.actStep = newStepDiscrete(cfg, rng)
	return dl, nil
}

func newStepDiscrete(cfg DiscreteConfig, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}
}

// alpha is the current entropy temperature.
func (dl *discreteLearner) alpha() float64 {
	if dl.cfg.Alpha > 0 {
		return dl.cfg.Alpha
	}
	return math.Exp(dl.logA)
}

// allowed returns the mask of obs, checked, or nil when there is none.
func (dl *discreteLearner) allowed(obs []float64) ([]bool, error) {
	if dl.cfg.ActionMask == nil {
		return nil, nil
	}
	m := dl.cfg.ActionMask(obs)
	if err := mask.Check(m, dl.n); err != nil {
		return nil, fmt.Errorf("sac: %w", err)
	}
	return m, nil
}

// update makes one critic step, one actor step and one temperature step on the
// batch, then moves the target critics.
func (dl *discreteLearner) update(batch []transition.Transition) error {
	n := len(batch)
	alpha := dl.alpha()
	states := make([][]float64, n)
	acts := make([]int, n)
	for i, t := range batch {
		states[i] = t.State
		acts[i] = int(t.Action[0])
	}

	// Targets: the reward plus the discounted expected soft value of the next state,
	// under the current policy restricted to the allowed actions.
	ys := make([]float64, n)
	for i, t := range batch {
		ys[i] = t.Reward
		if t.Done {
			continue
		}
		m, err := dl.allowed(t.NextState)
		if err != nil {
			return err
		}
		p, err := dl.pred.Predict(dl.actor, t.NextState)
		must.OK(err)
		q := restrict(p, m)
		q1, err := dl.pred.Predict(dl.targets[0], t.NextState)
		must.OK(err)
		q2, err := dl.pred.Predict(dl.targets[1], t.NextState)
		must.OK(err)
		var v float64
		for b := range q {
			if q[b] == 0 {
				continue
			}
			v += q[b] * (math.Min(q1[b], q2[b]) - alpha*logOf(q[b]))
		}
		ys[i] += dl.cfg.Gamma * v
	}

	// Critics: squared error on the action taken, one step per critic.
	for c := range dl.critics {
		grad := func(k int, y, dz []float64) float64 {
			e := y[acts[k]] - ys[k]
			dz[acts[k]] = e
			return 0.5 * e * e
		}
		if _, err := dl.critics[c].TrainBatchGradient(states, grad, dl.steps[c]); err != nil {
			return fmt.Errorf("sac: critic: %w", err)
		}
	}

	// Actor: minimize E_π[α log π − min Q] over the allowed actions. Its gradient
	// with respect to the logits is q_k(f_k − J), with f = α log q − Q and J = Σ q f.
	masks := make([][]bool, n)
	qmin := make([][]float64, n)
	for i, s := range states {
		m, err := dl.allowed(s)
		if err != nil {
			return err
		}
		masks[i] = m
		q1, err := dl.pred.Predict(dl.critics[0], s)
		must.OK(err)
		q2, err := dl.pred.Predict(dl.critics[1], s)
		must.OK(err)
		qmin[i] = make([]float64, dl.n)
		for b := range qmin[i] {
			qmin[i][b] = math.Min(q1[b], q2[b])
		}
	}
	var entropyMean float64
	actorGrad := func(k int, y, dz []float64) float64 {
		q := restrict(y, masks[k])
		entropyMean += entropyOf(q) / float64(n)
		return policyGradient(q, qmin[k], masks[k], alpha, dz)
	}
	if _, err := dl.actor.TrainBatchGradient(states, actorGrad, dl.actStep); err != nil {
		return fmt.Errorf("sac: actor: %w", err)
	}

	// Temperature: J(α) = α(H − H̄), so log α moves against α(H − H̄).
	if dl.cfg.Alpha == 0 {
		g := alpha * (entropyMean - dl.cfg.TargetEntropy)
		dl.logA = dl.adam.step(dl.logA, g, dl.cfg.LearningRate)
	}

	for c := range dl.critics {
		must.OK(dl.targets[c].Blend(dl.critics[c], dl.cfg.Tau))
	}
	return nil
}

// policyGradient returns the actor loss J = Σ_b q_b (α log q_b − Q_b) of one state
// and writes its gradient with respect to the logits into dz, which must be zero on
// entry. Actions outside the mask have probability zero and no gradient.
func policyGradient(q, qv []float64, m []bool, alpha float64, dz []float64) float64 {
	f := make([]float64, len(q))
	var j float64
	for b := range q {
		if q[b] == 0 {
			continue
		}
		f[b] = alpha*logOf(q[b]) - qv[b]
		j += q[b] * f[b]
	}
	for k := range q {
		if q[k] == 0 {
			continue
		}
		dz[k] = q[k] * (f[k] - j)
	}
	return j
}

// restrict returns the distribution p restricted to the allowed actions and
// renormalized; nil leaves p as it is.
func restrict(p []float64, m []bool) []float64 {
	if m == nil {
		return p
	}
	return mask.Renormalize(p, m)
}

func logOf(p float64) float64 { return math.Log(math.Max(p, 1e-12)) }

// entropyOf returns the entropy in nats of the distribution q.
func entropyOf(q []float64) float64 {
	h := 0.0
	for _, v := range q {
		if v > 0 {
			h -= v * logOf(v)
		}
	}
	return h
}

// sampleProbs draws an index with the probabilities p.
func sampleProbs(rng *rand.Rand, p []float64) int {
	u := rng.Float64()
	acc := 0.0
	for a, v := range p {
		acc += v
		if u < acc {
			return a
		}
	}
	return len(p) - 1
}

func (c DiscreteConfig) withDefaultsDiscrete(n int) (DiscreteConfig, error) {
	if c.TotalSteps <= 0 {
		return c, errors.New("sac: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if c.Tau == 0 {
		c.Tau = 0.005
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if c.BufferSize == 0 {
		c.BufferSize = 100_000
	}
	if c.BatchSize == 0 {
		c.BatchSize = 128
	}
	if c.Warmup == 0 {
		c.Warmup = 1000
	}
	if c.MaxGradNorm == 0 {
		c.MaxGradNorm = 10
	}
	if c.TargetEntropy == 0 {
		c.TargetEntropy = 0.98 * math.Log(float64(n))
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) || !(c.Tau > 0 && c.Tau <= 1) || !(c.LearningRate > 0) {
		return c, errors.New("sac: Gamma and Tau in (0, 1], LearningRate positive")
	}
	if c.BatchSize < 1 || c.BufferSize < c.BatchSize || c.Warmup < 0 || c.Alpha < 0 {
		return c, errors.New("sac: BatchSize positive, BufferSize at least BatchSize, Warmup and Alpha not negative")
	}
	if n < 2 {
		return c, errors.New("sac: a discrete policy needs at least two actions; with one action there is nothing to learn")
	}
	return c, nil
}
