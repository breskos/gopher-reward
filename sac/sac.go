// Package sac trains a soft actor-critic agent for continuous actions: a
// squashed Gaussian policy, two critics with target copies, a replay buffer,
// and a learned entropy temperature. The policy is trained along the
// reparameterized gradient through the critic, as in Haarnoja et al. (2018).
//
// A run is a pure function of its seed.
package sac

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/lagrange"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Episode reports the progress after one finished training episode.
type Episode struct {
	// Index counts the finished episodes from 1.
	Index int
	// Steps is the number of environment steps so far.
	Steps int
	// Return is the undiscounted return of the episode.
	Return float64
}

// Config configures a run. TotalSteps is required; zero fields take the
// defaults given below.
type Config struct {
	// TotalSteps is the number of environment steps; required.
	TotalSteps int
	// Hidden holds the neurons of each hidden layer, ReLU. Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Tau moves the target critics towards the critics after every update.
	// Default 0.005.
	Tau float64
	// LearningRate is the Adam step size of the actor and the critics. Default 1e-3.
	LearningRate float64
	// BufferSize is the number of transitions the replay buffer keeps. Default 100,000.
	BufferSize int
	// BatchSize is the number of transitions per update. Default 128.
	BatchSize int
	// Warmup is the number of steps with uniformly random actions before the
	// policy acts and learns. Default 1000.
	Warmup int
	// WarmupCorrelation, between 0 and 1, makes the warm-up actions correlated in
	// time: a_t = ρ·a_{t−1} + (1−ρ)·noise, clipped to the box in normalized units.
	// Uniform independent actions never reach the flag of the mountain car; the
	// correlated ones do, and the replay then holds the goal. Zero keeps the
	// uniform independent actions. Default 0.
	WarmupCorrelation float64
	// UpdatesPerStep is the number of gradient updates after every environment
	// step, each on its own batch. Default 1.
	UpdatesPerStep int
	// Alpha fixes the entropy temperature. Zero learns it, starting at 1, so
	// that the policy's entropy approaches TargetEntropy.
	Alpha float64
	// TargetEntropy is the entropy the learned temperature aims for. Zero means
	// −(number of action dimensions), the usual choice.
	TargetEntropy float64
	// MaxGradNorm clips the gradient norm of every update. Default 10.
	MaxGradNorm float64
	// Seed drives the environment, the exploration, the initialization and the
	// sampling of the replay buffer.
	Seed uint64

	// Critics is the number of critics. Zero takes 2, 5 with Quantiles or 10
	// with REDQ. Only 2 is allowed without Quantiles or REDQ.
	Critics int
	// REDQ turns on randomized ensembled double Q-learning (Chen et al. 2021):
	// Critics scalar critics, each target the minimum over a random subset of
	// Subset target critics, drawn anew for every sample, and a policy that
	// follows the mean of all critics. It is meant for many updates per step
	// (UpdatesPerStep, 20 in the paper). Not with Quantiles or CrossQ.
	REDQ bool
	// Subset is the number of target critics whose minimum forms the target with
	// REDQ. Zero takes 2; it must be at most Critics.
	Subset int
	// Quantiles, when positive, turns the critics into truncated quantile critics
	// (TQC): each outputs this many quantiles, and the target drops the largest
	// Drop values of each critic. Zero keeps the scalar critics.
	//
	// Experimental: on the pendulum TQC was not faster than SAC (docs/sac.md).
	Quantiles int
	// Drop is the number of quantiles of each critic that the target drops, with
	// Quantiles. Zero takes 2; it must be less than Quantiles.
	Drop int
	// Beta1 is the first moment decay of the Adam optimizer of every network.
	// Zero takes 0.9. The CrossQ paper uses 0.5; see the guide.
	Beta1 float64
	// CrossQ removes the target networks: the Bellman target is computed by the
	// critics themselves (see ensemble.go). Tau is not used. Without BatchNorm
	// the critics use layer normalization, a deviation from the paper.
	//
	// With BatchNorm, CrossQ reaches a return of −200 on the pendulum in fewer
	// environment steps than SAC on every seed of its gate (docs/sac.md).
	// Experimental without it: with layer normalization it is not shown to be
	// faster.
	CrossQ bool
	// BatchNorm, with CrossQ, normalizes the critics with batch normalization as
	// the paper does, in place of layer normalization: the critic of every update
	// computes Q(s, a) and Q(s', a') as one batch of twice BatchSize rows, so both
	// halves share the statistics of the batch, and the target comes from the
	// (s', a') half without a gradient, the lowest of the critics. The actor's
	// update reads the critics with their running statistics. The paper's setting
	// is &nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100_000}. Only with
	// CrossQ and scalar critics; nil keeps layer normalization. The actor is not
	// normalized.
	BatchNorm *nn.BatchNorm
	// Relabel, when set, is called at the end of every episode with the
	// episode's transitions in order. The transitions it returns are added to the
	// replay buffer after the episode's own. Hindsight experience replay uses it
	// (see her.Hook). The slice passed in is reused for the next episode, so
	// Relabel must not keep it. Nil adds nothing.
	Relabel func(episode []transition.Transition) []transition.Transition
	// CheckpointEvery, when positive, takes a checkpoint every that many steps
	// and passes it to OnCheckpoint. Zero takes none.
	CheckpointEvery int
	// OnCheckpoint receives each checkpoint; a non-nil error stops the run. It
	// must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
	// Constraint, when set, keeps the cost of an episode near Constraint.Limit:
	// the environment must report the cost of each step (env.WithCost). Nil learns
	// without a constraint. See [Constraint].
	Constraint *Constraint
	// Constraints keeps several costs each near its own limit, one constraint
	// per cost of an environment that reports several (env.WithCosts), in the
	// order of the costs. Each cost has its own critic with a target and its own
	// multiplier; the actor follows (Q_reward − Σ λ_k·Q_cost,k) / (1 + Σ λ_k).
	// Set Constraint or Constraints, not both.
	Constraints []Constraint
	// Progress, when not nil, is called after every finished training
	// episode. It runs on the training goroutine; a slow callback slows the
	// run.
	Progress func(Episode)
}

// Result is the outcome of a run.
type Result struct {
	// Actor is the policy network. Its output is the means and the raw log
	// standard deviations; Policy acts with it.
	Actor *nn.Network
	// Center and Scale map the squashed action to the action box.
	Center, Scale []float64
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Lambda is the multiplier of the cost constraint at the end of the run; zero
	// without a constraint.
	Lambda float64
	// Costs holds the cost of every finished episode, in order; empty without a
	// constraint. With Constraints it is the first cost.
	Costs []float64
	// Lambdas holds the multiplier of every constraint at the end of the run, and
	// AllCosts the cost of every finished episode for every constraint, both in
	// the order of the constraints; nil without a constraint. Lambdas[0] is
	// Lambda and AllCosts[0] is Costs.
	Lambdas  []float64
	AllCosts [][]float64
	// Updates is the number of gradient updates made.
	Updates int
	// Alpha is the final entropy temperature.
	Alpha float64
}

// Train learns a policy on e. The action space must be a Box.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	if e == nil {
		return nil, errors.New("sac: Train needs an environment; pass the environment to learn in")
	}
	return run(ctx, e, cfg, nil)
}

// Resume continues a run from a checkpoint taken by an earlier run with the same
// environment and configuration. The networks, the optimizers, the replay log,
// the temperature, the random sources and the counters are restored; the continued
// run makes the same steps and updates an uninterrupted run would make, provided
// the environment has a snapshot (see [Checkpoint.HasEnvState]). Without one the
// episode in progress is replaced by a new one.
func Resume(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("sac: Resume needs a checkpoint; use Train to start a run without one")
	}
	return run(ctx, e, cfg, from)
}

func run(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	box, ok := e.ActionSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("sac: the action space must be a Box, got %T; use TrainDiscrete for discrete actions", e.ActionSpace())
	}
	cfg, err := cfg.withDefaults(box.Dim())
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	var lastCosts func() []float64 // the costs of the last step, one per constraint
	if len(cfg.Constraints) > 0 {
		r, ok := e.(env.CostsReporter)
		if !ok {
			return nil, errors.New("sac: Constraints needs an environment that reports several costs, such as env.WithCosts")
		}
		if r.Costs() != len(cfg.Constraints) {
			return nil, fmt.Errorf("sac: %d Constraints for an environment that reports %d costs; give one constraint per cost", len(cfg.Constraints), r.Costs())
		}
		lastCosts = r.LastCosts
	} else if cfg.Constraint != nil {
		r, ok := e.(env.CostReporter)
		if !ok {
			return nil, errNoCostReport
		}
		lastCosts = func() []float64 { return []float64{r.LastCost()} }
	}
	dim := box.Dim()
	low, high := box.Low(), box.High()
	center := make([]float64, dim)
	scale := make([]float64, dim)
	for j := range dim {
		center[j] = (low[j] + high[j]) / 2
		scale[j] = (high[j] - low[j]) / 2
		if !(scale[j] > 0) {
			return nil, fmt.Errorf("sac: action dimension %d has an empty range", j)
		}
	}

	envSrc := rand.NewPCG(cfg.Seed, 11)
	netSrc := rand.NewPCG(cfg.Seed, 22)
	exploreSrc := rand.NewPCG(cfg.Seed, 33)
	batchSrc := rand.NewPCG(cfg.Seed, 44)
	envRng := rand.New(envSrc)
	netRng := rand.New(netSrc)
	exploreRng := rand.New(exploreSrc)
	batchRng := rand.New(batchSrc)
	var batchBuf []transition.Transition // reused by every update
	pred := infer.NewCache()

	var (
		obs        []float64
		actor      *nn.Network
		ens        *ensemble
		c1, c2     *nn.Network
		t1, t2     *nn.Network
		step1      nn.Step
		step2      nn.Step
		actorStep  nn.Step
		buffer     *transition.Log
		logAlpha   float64
		alphaOpt   scalarAdam
		warmPrev   = make([]float64, dim) // normalized previous warm-up action
		res        *Result
		episode    float64
		episodeLog []transition.Transition // kept only for Config.Relabel
		lastCP     = -1                    // the step of the last checkpoint, so a resume does not write it again
		cq, tq     *nn.Network             // cost critic and its target, with a Constraint
		cqStep     nn.Step
		lambda     float64        // multiplier of the cost constraint
		dual       lagrange.State // state of the multiplier's controller
		epCost     float64        // cost of the episode in progress
		extra      []*extraCost   // the constraints after the first, with Constraints
	)
	learnAlpha := cfg.Alpha == 0 // the temperature is learned unless Alpha is fixed
	if from == nil {
		obs, err = e.Reset(envRng)
		if err != nil {
			return nil, fmt.Errorf("sac: reset: %w", err)
		}
		od := len(obs)
		actor, err = nn.New(nn.Config{
			Inputs: od, Hidden: cfg.Hidden, Outputs: 2 * dim,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
		})
		if err != nil {
			return nil, fmt.Errorf("sac: actor: %w", err)
		}
		if cfg.ensembleOn() {
			ens = newEnsemble(cfg, pred, actor, od, dim, center, scale, netRng, exploreRng)
			actorStep = ens.actorStep
		} else {
			newCritic := func() (*nn.Network, error) {
				return nn.New(nn.Config{
					Inputs: od + dim, Hidden: cfg.Hidden, Outputs: 1,
					HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
				})
			}
			c1, err = newCritic()
			must.OK(err)
			c2, err = newCritic()
			must.OK(err)
			t1, t2 = c1.Clone(), c2.Clone()
			stepOf := func() nn.Step {
				return nn.Step{Optimizer: nn.Adam(cfg.Beta1, 0.999, 1e-8), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
			}
			actorStep, step1, step2 = stepOf(), stepOf(), stepOf()
		}
		if cfg.Constraint != nil {
			cq, err = nn.New(nn.Config{
				Inputs: od + dim, Hidden: cfg.Hidden, Outputs: 1,
				HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
			})
			if err != nil {
				return nil, fmt.Errorf("sac: cost critic: %w", err)
			}
			tq = cq.Clone()
			cqStep = nn.Step{Optimizer: nn.Adam(cfg.Beta1, 0.999, 1e-8), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
			for _, c := range cfg.extraConstraints() {
				x, err := newExtraCost(c, od+dim, cfg, netRng)
				if err != nil {
					return nil, err
				}
				extra = append(extra, x)
			}
		}
		buffer, err = transition.NewLog(cfg.BufferSize) // BufferSize is positive after the defaults
		must.OK(err)
		if cfg.Alpha > 0 {
			logAlpha = math.Log(cfg.Alpha)
		}
		res = &Result{Actor: actor, Center: center, Scale: scale}
	} else {
		rs, err := from.restore(e, cfg, dim, runState{
			envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc,
			netRng: netRng, exploreRng: exploreRng, pred: pred, center: center, scale: scale, e: e,
		})
		if err != nil {
			return nil, err
		}
		obs, actor, ens = rs.obs, rs.actor, rs.ens
		c1, c2, t1, t2 = rs.c1, rs.c2, rs.t1, rs.t2
		step1, step2, actorStep = rs.step1, rs.step2, rs.actorStep
		buffer, logAlpha, alphaOpt = rs.buffer, rs.logAlpha, rs.alphaOpt
		cq, tq, cqStep, lambda, dual, epCost, extra = rs.cq, rs.tq, rs.cqStep, rs.lambda, rs.dual, rs.epCost, rs.extra
		warmPrev, res, episode, episodeLog = rs.warmPrev, rs.res, rs.episode, rs.episodeLog
		lastCP = from.Steps
		if obs == nil { // no environment snapshot: the episode in progress starts again
			obs, err = e.Reset(envRng)
			if err != nil {
				return nil, fmt.Errorf("sac: reset: %w", err)
			}
			episode, episodeLog = 0, nil
		}
	}
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			res.Alpha, res.Lambda, res.Lambdas = math.Exp(logAlpha), lambda, lambdasOf(cfg, lambda, extra)
			return res, err
		}
		if cfg.CheckpointEvery > 0 && res.Steps > 0 && res.Steps != lastCP && res.Steps%cfg.CheckpointEvery == 0 {
			cp, err := (runState{
				obs: obs, actor: actor, ens: ens, c1: c1, c2: c2, t1: t1, t2: t2,
				step1: step1, step2: step2, actorStep: actorStep, logAlpha: logAlpha, alphaOpt: alphaOpt,
				buffer: buffer, warmPrev: warmPrev, res: res, episode: episode, episodeLog: episodeLog,
				envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc,
				netRng: netRng, exploreRng: exploreRng, pred: pred, center: center, scale: scale, e: e,
				cq: cq, tq: tq, cqStep: cqStep, lambda: lambda, dual: dual, epCost: epCost, extra: extra,
			}).checkpoint()
			if err != nil {
				res.Alpha, res.Lambda, res.Lambdas = math.Exp(logAlpha), lambda, lambdasOf(cfg, lambda, extra)
				return res, err
			}
			if err := cfg.OnCheckpoint(cp); err != nil {
				res.Alpha, res.Lambda, res.Lambdas = math.Exp(logAlpha), lambda, lambdasOf(cfg, lambda, extra)
				return res, fmt.Errorf("sac: checkpoint: %w", err)
			}
			lastCP = res.Steps
		}
		var action []float64
		if res.Steps < cfg.Warmup {
			action = make([]float64, dim)
			if cfg.WarmupCorrelation == 0 {
				for j := range dim {
					action[j] = low[j] + exploreRng.Float64()*(high[j]-low[j])
				}
			} else {
				rho := cfg.WarmupCorrelation
				for j := range dim {
					n := rho*warmPrev[j] + (1-rho)*2*(exploreRng.Float64()*2-1)
					warmPrev[j] = max(-1, min(1, n))
					action[j] = center[j] + scale[j]*warmPrev[j]
				}
			}
		} else {
			action, _, err = sampleAction(pred, actor, obs, exploreRng, center, scale)
			if err != nil {
				return res, err
			}
		}

		st, err := e.Step(action)
		if err != nil {
			return res, fmt.Errorf("sac: step: %w", err)
		}
		res.Steps++
		episode += st.Reward
		cost := 0.0
		var costs []float64 // every cost, with Constraints of more than one
		if lastCosts != nil {
			all := lastCosts()
			cost = all[0]
			epCost += cost
			for k, x := range extra {
				x.epCost += all[k+1]
			}
			if extra != nil {
				costs = all
			}
		}
		// Done means termination only: a truncated episode is bootstrapped from
		// its last observation.
		tr := transition.Transition{
			State: obs, Action: action, Reward: st.Reward,
			NextState: st.Observation, Done: st.Terminated, Probability: 1, Cost: cost, Costs: costs,
		}
		if err := buffer.Append(tr); err != nil {
			return res, fmt.Errorf("sac: transition: %w", err)
		}
		if cfg.Relabel != nil {
			episodeLog = append(episodeLog, tr)
		}
		if st.Done() {
			res.Returns = append(res.Returns, episode)
			if cfg.Progress != nil {
				cfg.Progress(Episode{Index: len(res.Returns), Steps: res.Steps, Return: episode})
			}
			episode = 0
			if cfg.Constraint != nil {
				res.Costs = append(res.Costs, epCost)
				dual = cfg.Constraint.controller().Step(dual, epCost)
				lambda = dual.Lambda
				epCost = 0
				for _, x := range extra {
					x.finish()
				}
				res.AllCosts = allCostsOf(res.Costs, extra)
			}
			if cfg.Relabel != nil {
				for _, extra := range cfg.Relabel(episodeLog) {
					if err := buffer.Append(extra); err != nil {
						return res, fmt.Errorf("sac: relabelled transition: %w", err)
					}
				}
				episodeLog = episodeLog[:0]
			}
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
		for range cfg.UpdatesPerStep {
			alpha := math.Exp(logAlpha)
			batch, err := buffer.SampleInto(batchRng, batchBuf, cfg.BatchSize)
			if err != nil {
				return res, fmt.Errorf("sac: sample: %w", err)
			}
			batchBuf = batch
			var g updateStats
			if ens != nil {
				g, err = ens.update(batch, alpha)
			} else {
				g, err = update(batch, update3{
					pred: pred, actor: actor, c1: c1, c2: c2, t1: t1, t2: t2,
					step1: step1, step2: step2, actorStep: actorStep,
					center: center, scale: scale, alpha: alpha, cfg: cfg, rng: exploreRng,
					cq: cq, tq: tq, cqStep: cqStep, lambda: lambda, extra: extra,
				})
			}
			if err != nil {
				return res, err
			}
			res.Updates++
			if learnAlpha {
				// The temperature descends the loss −α·(log π + H_target), whose
				// gradient in log α is −α·(mean log π + H_target).
				logAlpha = alphaOpt.step(logAlpha, g.dLogAlpha, cfg.LearningRate)
			}
			if ens != nil {
				if err := ens.blend(); err != nil {
					return res, err
				}
			} else {
				if err := t1.Blend(c1, cfg.Tau); err != nil {
					return res, err
				}
				if err := t2.Blend(c2, cfg.Tau); err != nil {
					return res, err
				}
				if cq != nil {
					if err := tq.Blend(cq, cfg.Tau); err != nil {
						return res, err
					}
				}
				for _, x := range extra {
					if err := x.tq.Blend(x.cq, cfg.Tau); err != nil {
						return res, err
					}
				}
			}
		}
	}
	res.Alpha, res.Lambda, res.Lambdas = math.Exp(logAlpha), lambda, lambdasOf(cfg, lambda, extra)
	return res, nil
}

// Policy returns the policy to deploy, in the form eval.Run takes: it acts
// with the mean of the squashed
// Gaussian, the usual choice for evaluation.
func (r *Result) Policy() eval.Policy {
	return func(obs []float64) []float64 {
		y, err := r.Actor.Predict(obs)
		if err != nil {
			return make([]float64, len(r.Scale))
		}
		d := len(r.Scale)
		a := make([]float64, d)
		for j := range d {
			a[j] = r.Center[j] + r.Scale[j]*math.Tanh(y[j])
		}
		return a
	}
}

// sampleAction draws an action from the policy in the observation and returns
// it with its log density.
func sampleAction(pred *infer.Cache, actor *nn.Network, obs []float64, rng *rand.Rand, center, scale []float64) ([]float64, float64, error) {
	y, err := pred.Predict(actor, obs)
	if err != nil {
		return nil, 0, fmt.Errorf("sac: act: %w", err)
	}
	eps := normal(rng, len(scale))
	a, _, logp := squash(y, eps, center, scale)
	return a, logp, nil
}

func normal(rng *rand.Rand, n int) []float64 {
	eps := make([]float64, n)
	normalInto(rng, eps)
	return eps
}

// normalInto fills dst with standard normal draws, in the order normal uses.
func normalInto(rng *rand.Rand, dst []float64) {
	for j := range dst {
		dst[j] = rng.NormFloat64()
	}
}

// update3 bundles the networks and settings of one update.
type update3 struct {
	pred           *infer.Cache
	actor          *nn.Network
	c1, c2, t1, t2 *nn.Network
	step1, step2   nn.Step
	actorStep      nn.Step
	center, scale  []float64
	alpha          float64
	cfg            Config
	rng            *rand.Rand
	cq, tq         *nn.Network // cost critic and its target, nil without a Constraint
	cqStep         nn.Step
	lambda         float64      // multiplier of the cost constraint
	extra          []*extraCost // the constraints after the first
}

type updateStats struct {
	dLogAlpha float64
}

// update makes one gradient step on the critics and the actor for a batch. Its
// buffers are allocated once per update, not per sample; the random draws and the
// arithmetic are those of sampleAction, so the results do not change.
func update(batch []transition.Transition, u update3) (updateStats, error) {
	n := len(batch)
	dim := len(u.scale)
	var stats updateStats
	a := make([]float64, dim) // scratch: a sampled action
	scratchU := make([]float64, dim)

	// Targets: the reward plus the discounted soft value of the next state,
	// with the next action drawn from the current policy.
	ys := make([]float64, n)
	var ysc []float64 // cost targets, with a Constraint
	if u.cq != nil {
		ysc = make([]float64, n)
	}
	yse := make([][]float64, len(u.extra)) // the cost targets of the other constraints
	for k := range yse {
		yse[k] = make([]float64, n)
	}
	states := make([][]float64, n)
	x := make([]float64, len(batch[0].NextState)+dim) // scratch: next state and action
	teps := make([]float64, dim)                      // scratch: noise of the target
	for i, t := range batch {
		states[i] = t.State
		ys[i] = t.Reward
		if ysc != nil {
			ysc[i] = t.Cost
		}
		for k := range yse {
			yse[k][i] = t.Costs[k+1]
		}
		if t.Done {
			continue
		}
		y, err := u.pred.Predict(u.actor, t.NextState)
		must.OK(err)
		normalInto(u.rng, teps)
		logp := squashInto(a, scratchU, y, teps, u.center, u.scale)
		copy(x, t.NextState)
		copy(x[len(t.NextState):], a)
		q1, err := u.pred.Predict(u.t1, x)
		must.OK(err)
		q2, err := u.pred.Predict(u.t2, x)
		must.OK(err)
		ys[i] += u.cfg.Gamma * (math.Min(q1[0], q2[0]) - u.alpha*logp)
		if ysc != nil {
			qc, err := u.pred.Predict(u.tq, x)
			must.OK(err)
			ysc[i] += u.cfg.Gamma * qc[0]
		}
		for k, xc := range u.extra {
			qc, err := u.pred.Predict(xc.tq, x)
			must.OK(err)
			yse[k][i] += u.cfg.Gamma * qc[0]
		}
	}

	// Critics: squared error on the target, for each critic.
	xs := make([][]float64, n)
	width := len(batch[0].State) + len(batch[0].Action)
	xsFlat := make([]float64, n*width)
	for i, t := range batch {
		xs[i] = xsFlat[i*width : (i+1)*width]
		copy(xs[i], t.State)
		copy(xs[i][len(t.State):], t.Action)
	}
	grad := func(i int, y, dz []float64) float64 {
		e := y[0] - ys[i]
		dz[0] = e
		return 0.5 * e * e
	}
	if _, err := u.c1.TrainBatchGradient(xs, grad, u.step1); err != nil {
		return updateStats{}, fmt.Errorf("sac: critic: %w", err)
	}
	if _, err := u.c2.TrainBatchGradient(xs, grad, u.step2); err != nil {
		return updateStats{}, fmt.Errorf("sac: critic: %w", err)
	}
	if u.cq != nil {
		gradCost := func(i int, y, dz []float64) float64 {
			e := y[0] - ysc[i]
			dz[0] = e
			return 0.5 * e * e
		}
		if _, err := u.cq.TrainBatchGradient(xs, gradCost, u.cqStep); err != nil {
			return updateStats{}, fmt.Errorf("sac: cost critic: %w", err)
		}
	}
	for k, xc := range u.extra {
		ys := yse[k]
		gradCost := func(i int, y, dz []float64) float64 {
			e := y[0] - ys[i]
			dz[0] = e
			return 0.5 * e * e
		}
		if _, err := xc.cq.TrainBatchGradient(xs, gradCost, xc.step); err != nil {
			return updateStats{}, fmt.Errorf("sac: cost critic %d: %w", k+2, err)
		}
	}

	// Actor: the policy follows the reparameterized gradient through the critic
	// that is lower at the sampled action.
	eps := make([][]float64, n)
	epsFlat := make([]float64, n*dim)
	ys2 := make([][]float64, n) // actor outputs for the states
	od := u.actor.OutputSize()
	ys2flat := make([]float64, n*od)
	ax := make([][]float64, n) // critic inputs (state, sampled action)
	sw := len(states[0]) + dim
	axFlat := make([]float64, n*sw)
	for i := range batch {
		e := epsFlat[i*dim : (i+1)*dim]
		normalInto(u.rng, e)
		y, err := u.pred.Predict(u.actor, states[i])
		must.OK(err)
		squashInto(a, scratchU, y, e, u.center, u.scale)
		ys2[i] = ys2flat[i*od : (i+1)*od]
		copy(ys2[i], y)
		eps[i] = e
		ax[i] = axFlat[i*sw : (i+1)*sw]
		copy(ax[i], states[i])
		copy(ax[i][len(states[i]):], a)
	}
	dq1, err := inputActionGradients(u.c1, ax, dim)
	if err != nil {
		return updateStats{}, err
	}
	dq2, err := inputActionGradients(u.c2, ax, dim)
	if err != nil {
		return updateStats{}, err
	}
	dq := make([][]float64, n)
	logps := make([]float64, n)
	for i := range batch {
		q1, err := u.pred.Predict(u.c1, ax[i])
		must.OK(err)
		q2, err := u.pred.Predict(u.c2, ax[i])
		must.OK(err)
		if q1[0] <= q2[0] {
			dq[i] = dq1[i]
		} else {
			dq[i] = dq2[i]
		}
		logps[i] = squashInto(a, scratchU, ys2[i], eps[i], u.center, u.scale)
	}
	if u.cq != nil {
		// The actor follows (Q_reward − λ·Q_cost) / (1 + λ): the gradient of the
		// reward critic less λ times that of the cost critic, divided by 1 + λ so
		// that the critic term keeps its scale next to the entropy term.
		dqc, err := inputActionGradients(u.cq, ax, dim)
		if err != nil {
			return updateStats{}, err
		}
		dqe := make([][][]float64, len(u.extra))
		total := u.lambda
		for k, xc := range u.extra {
			if dqe[k], err = inputActionGradients(xc.cq, ax, dim); err != nil {
				return updateStats{}, err
			}
			total += xc.lambda
		}
		for i := range dq {
			eff := make([]float64, dim)
			for j := range eff {
				v := dq[i][j] - u.lambda*dqc[i][j]
				for k, xc := range u.extra {
					v -= xc.lambda * dqe[k][i][j]
				}
				eff[j] = v / (1 + total)
			}
			dq[i] = eff
		}
	}
	actorGradFn := func(i int, y, dz []float64) float64 {
		actorGrad(y, eps[i], dq[i], u.scale, u.alpha, dz)
		return actorLoss(y, eps[i], dq[i], u.center, u.scale, u.alpha)
	}
	if _, err := u.actor.TrainBatchGradient(states, actorGradFn, u.actorStep); err != nil {
		return updateStats{}, fmt.Errorf("sac: actor: %w", err)
	}

	if u.cfg.Alpha == 0 {
		// Mean log π over the batch and the target entropy give the temperature gradient.
		mean := 0.0
		for _, lp := range logps {
			mean += lp
		}
		mean /= float64(n)
		stats.dLogAlpha = -u.alpha * (mean + u.cfg.TargetEntropy)
	}
	return stats, nil
}

// inputActionGradients returns, for every sample, the gradient of the critic's
// output with respect to the action part of its input.
func inputActionGradients(c *nn.Network, xs [][]float64, dim int) ([][]float64, error) {
	grads, _, err := c.InputGradients(xs, func(_ int, _, dz []float64) float64 {
		dz[0] = 1
		return 0
	})
	if err != nil {
		return nil, fmt.Errorf("sac: input gradients: %w", err)
	}
	out := make([][]float64, len(grads))
	for i, g := range grads {
		out[i] = g[len(g)-dim:]
	}
	return out, nil
}

// withEnsemble fills in the defaults of the critics and checks them.
func (c Config) withEnsemble() (Config, error) {
	if c.Quantiles < 0 || c.Critics < 0 || c.Drop < 0 || c.Subset < 0 {
		return c, errors.New("sac: Quantiles, Critics, Drop and Subset must not be negative; 0 takes the default")
	}
	if c.Subset != 0 && !c.REDQ {
		return c, errors.New("sac: Subset needs REDQ; set REDQ or leave Subset at 0")
	}
	if c.BatchNorm != nil {
		if !c.CrossQ || c.Quantiles > 0 {
			return c, errors.New("sac: BatchNorm needs CrossQ with scalar critics (Quantiles 0); it normalizes the critics in place of layer normalization")
		}
		bn := *c.BatchNorm
		if _, err := nn.New(nn.Config{Inputs: 1, Hidden: []int{1}, Outputs: 1, BatchNorm: &bn}); err != nil {
			return c, fmt.Errorf("sac: BatchNorm: %w", err)
		}
	}
	if c.REDQ {
		if c.Quantiles > 0 || c.CrossQ {
			return c, errors.New("sac: REDQ takes scalar critics with targets; it cannot be combined with Quantiles or CrossQ")
		}
		if c.Critics == 0 {
			c.Critics = 10
		}
		if c.Subset == 0 {
			c.Subset = 2
		}
		if c.Critics < 2 || c.Subset > c.Critics {
			return c, fmt.Errorf("sac: REDQ needs at least 2 critics and a Subset of at most Critics, got %d critics and a subset of %d; the paper takes 10 and 2", c.Critics, c.Subset)
		}
		return c, nil
	}
	if c.Quantiles == 0 {
		if c.Drop != 0 {
			return c, errors.New("sac: Drop needs Quantiles; set Quantiles (25 in the paper) or leave Drop at 0")
		}
		if c.Critics != 0 && c.Critics != 2 {
			return c, fmt.Errorf("sac: %d critics need Quantiles (TQC); the scalar twin critics take Critics 0 or 2", c.Critics)
		}
		c.Critics = 2
		return c, nil
	}
	if c.Critics == 0 {
		c.Critics = 5
	}
	if c.Critics < 2 {
		return c, fmt.Errorf("sac: TQC needs at least 2 critics, got %d; 5 is the default with Quantiles", c.Critics)
	}
	if c.Drop == 0 {
		c.Drop = 2
	}
	if c.Drop >= c.Quantiles {
		return c, fmt.Errorf("sac: Drop %d must be less than Quantiles %d; the paper drops 2 of 25", c.Drop, c.Quantiles)
	}
	return c, nil
}

// ensembleOn reports whether the run uses the ensemble variants (TQC, CrossQ or
// REDQ).
func (c Config) ensembleOn() bool { return c.Quantiles > 0 || c.CrossQ || c.REDQ }

func (c Config) withDefaults(dim int) (Config, error) {
	if c.CheckpointEvery < 0 {
		return c, errors.New("sac: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if c.CheckpointEvery > 0 && c.OnCheckpoint == nil {
		return c, errors.New("sac: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	if c.Constraint != nil && len(c.Constraints) > 0 {
		return c, errors.New("sac: set Constraint for one cost or Constraints for several, not both")
	}
	if len(c.Constraints) > 0 {
		cs := make([]Constraint, len(c.Constraints))
		for k, con := range c.Constraints {
			cc, err := con.withDefaults()
			if err != nil {
				return c, fmt.Errorf("sac: Constraints[%d]: %w", k, err)
			}
			cs[k] = cc
		}
		// The first constraint runs as Constraint; the others are extraConstraints.
		c.Constraints = cs
		c.Constraint = &c.Constraints[0]
	}
	if c.Constraint != nil {
		if c.ensembleOn() {
			return c, errors.New("sac: a Constraint is not supported with quantile critics, CrossQ or REDQ yet")
		}
		cc, err := c.Constraint.withDefaults()
		if err != nil {
			return c, err
		}
		c.Constraint = &cc
	}
	if c.TotalSteps <= 0 {
		return c, errors.New("sac: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, errors.New("sac: Gamma must be in (0, 1], the discount factor; 0.99 is the usual choice")
	}
	if c.Tau == 0 {
		c.Tau = 0.005
	}
	if !(c.Tau > 0 && c.Tau <= 1) {
		return c, errors.New("sac: Tau must be in (0, 1], the soft-update rate of the target critics; 0.005 is the default")
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if c.Beta1 == 0 {
		c.Beta1 = 0.9
	}
	if !(c.Beta1 > 0 && c.Beta1 < 1) {
		return c, errors.New("sac: Beta1 must be in (0, 1), the Adam first moment decay; 0.9 is the default and 0.5 the CrossQ paper's")
	}
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return c, errors.New("sac: LearningRate must be positive and finite; 1e-3 is the default")
	}
	if c.BufferSize == 0 {
		c.BufferSize = 100_000
	}
	if c.BatchSize == 0 {
		c.BatchSize = 128
	}
	if c.BatchSize < 1 || c.BufferSize < c.BatchSize {
		return c, errors.New("sac: BufferSize must be at least BatchSize, and BatchSize positive; raise BufferSize or lower BatchSize")
	}
	if c.UpdatesPerStep == 0 {
		c.UpdatesPerStep = 1
	}
	if c.UpdatesPerStep < 0 {
		return c, errors.New("sac: UpdatesPerStep must be positive; 1 is the default, 4 gives four updates per environment step")
	}
	if !(c.WarmupCorrelation >= 0 && c.WarmupCorrelation < 1) {
		return c, errors.New("sac: WarmupCorrelation must be in [0, 1); 0 keeps the uniform warm-up actions")
	}
	if c.Warmup == 0 {
		c.Warmup = 1000
	}
	if c.Alpha < 0 || math.IsNaN(c.Alpha) || math.IsInf(c.Alpha, 0) {
		return c, errors.New("sac: Alpha must be finite and not negative; 0 learns the entropy temperature")
	}
	c, err := c.withEnsemble()
	if err != nil {
		return c, err
	}
	if c.TargetEntropy == 0 {
		c.TargetEntropy = -float64(dim)
	}
	if c.MaxGradNorm == 0 {
		c.MaxGradNorm = 10
	}
	return c, nil
}
