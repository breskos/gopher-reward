// Package pg trains a policy with policy gradients: advantage actor-critic
// (A2C) and proximal policy optimization (PPO).
//
// For discrete actions the policy is a softmax network over the actions; for a
// Box action space it is a Gaussian whose mean and log standard deviation are
// the outputs of the network. The critic is a network that estimates the value
// of an observation. Both are trained with gopher-learn:
// the policy with its gradient at the logits (nn.Network.TrainBatchGradient),
// the critic with the squared error to the returns. A run is a pure function of
// its seed: the same configuration gives the same networks.
package pg

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/rollout"
	"github.com/breskos/gopher-reward/space"
)

// Method selects the policy gradient algorithm.
type Method int

const (
	// PPO is proximal policy optimization: several epochs of minibatch updates
	// on every rollout, with the probability ratio clipped to 1 ± ClipEpsilon.
	PPO Method = iota + 1
	// A2C is advantage actor-critic: one update of the policy per rollout,
	// without clipping or epochs.
	A2C
	// TRPO is trust-region policy optimization: one natural-gradient step per
	// rollout, limited by the mean KL divergence MaxKL, with a line search. The
	// critic is fitted with Epochs passes.
	TRPO
)

// String returns the name of the method.
func (m Method) String() string {
	switch m {
	case PPO:
		return "ppo"
	case A2C:
		return "a2c"
	case TRPO:
		return "trpo"
	}
	return fmt.Sprintf("method(%d)", int(m))
}

// Config configures a run. The zero value is not usable: Method and
// TotalSteps are required. Other zero fields take the defaults given below.
type Config struct {
	// Method selects the algorithm; required.
	Method Method
	// TotalSteps is the number of environment steps to train for; required.
	TotalSteps int
	// Rollout is the number of steps collected before each update. Default
	// 1024 for PPO and 256 for A2C.
	Rollout int
	// Hidden holds the neurons of each hidden layer of the policy and the
	// critic. Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Lambda is the GAE parameter. Default 0.95.
	Lambda float64
	// LearningRate is the Adam step size of both networks. Default 3e-4.
	LearningRate float64
	// Epochs is the number of passes over a rollout for PPO. Default 10. A2C
	// always makes one pass.
	Epochs int
	// MiniBatch is the number of steps per update of PPO. Default 64. A2C
	// updates on the whole rollout.
	MiniBatch int
	// ClipEpsilon is the clipping range of PPO. Default 0.2.
	ClipEpsilon float64
	// TargetKL stops the epochs of PPO early when the mean approximate KL
	// divergence between the new and the old policy exceeds it. Default 0.02;
	// negative disables the check.
	TargetKL float64
	// EntropyCoef weights the entropy bonus that keeps the policy exploring.
	// Default 0.01; negative disables it.
	EntropyCoef float64
	// EntropyCoefEnd, when set, makes the weight decay linearly from
	// EntropyCoef at the first update to EntropyCoefEnd at TotalSteps, so the
	// policy explores less as it learns. Zero keeps EntropyCoef constant.
	EntropyCoefEnd float64
	// MaxGradNorm clips the overall gradient norm of each update. Default 0.5.
	MaxGradNorm float64
	// NormalizeValues trains the critic on returns scaled to zero mean and unit
	// standard deviation over each rollout, and scales its outputs back. Off by
	// default. Returns of a task with large rewards, such as −16 per step on the
	// pendulum, are otherwise far from the critic's initial outputs, and the
	// critic learns them slowly; the advantages are normalized either way.
	NormalizeValues bool
	// MaxKL is the trust region of TRPO: the mean KL divergence between the old
	// and the new policy that one step may not exceed. Default 0.01.
	MaxKL float64
	// ActionMask, for a discrete action space, returns for an observation which
	// actions are allowed: true for each allowed action. The policy is the
	// softmax restricted to the allowed actions, in the sampling, in the loss and
	// in the entropy bonus, so a forbidden action is never taken and gets no
	// gradient. Nil allows every action. Evaluate the trained actor with
	// MaskedGreedy and the same mask, or with Result.Policy.
	//
	// For a multi-discrete space the mask has one entry per choice of every
	// dimension, the dimensions one after the other (sizes[0] entries, then
	// sizes[1], …), and every dimension needs an allowed choice. Each dimension
	// is restricted on its own; MaskedMultiGreedy evaluates the actor.
	ActionMask func(obs []float64) []bool
	// Seed drives the environment resets, the action sampling, the weight
	// initialization and the minibatch order.
	Seed uint64
	// Progress, when not nil, is called after every update with the progress
	// of the run. It runs on the training goroutine; a slow callback slows the
	// run.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// updates and passes it to OnCheckpoint. Zero takes none.
	CheckpointEvery int
	// OnCheckpoint receives each checkpoint. A non-nil error stops the run and is
	// returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
	// Constraint keeps the mean cost per episode at or below a limit with a
	// Lagrange multiplier. The environment must report a cost (see
	// env.WithCost). Nil trains without a constraint.
	Constraint *Constraint
	// Constraints keeps several costs each at or below its own limit, one
	// constraint per cost of an environment that reports several (see
	// env.WithCosts), in the order of the costs. Each cost has its own critic and
	// multiplier. Set Constraint or Constraints, not both.
	Constraints []Constraint
	// Intrinsic trains a value head of its own for an intrinsic reward that the
	// environment reports apart from its reward, such as the bonus of
	// rnd.WrapIntrinsic (see env.IntrinsicReporter). Nil trains on the reward
	// alone. Not with checkpoints yet.
	//
	// Experimental: on the sparse grid it is not better than the bonus added
	// to the reward (docs/exploration.md).
	Intrinsic *Intrinsic

	// GSDE turns on state-dependent exploration for a Box action space, with PPO
	// or A2C: the actor gives only the mean, and the noise is a matrix applied to
	// the actor's last hidden features, drawn at the start of every rollout and
	// then every SDEEvery steps (see sde.go). Within a draw the same state gives
	// the same action, so the exploration is smooth in time. The log standard deviations are learned
	// parameters of their own, in Result.SDELogStd.
	//
	// Experimental: its pendulum gate is met, but the default Gaussian is better
	// there (docs/exploration.md).
	GSDE bool
	// SDEEvery is the number of steps between two draws of the noise with GSDE.
	// Zero takes 8; −1 draws it once per rollout. On the pendulum (reward scaled
	// by 0.1, a million steps, rollouts of 2048) one draw per rollout stayed
	// near the random level (about −850 on two seeds), every 8 steps reached
	// about −176, close to the default Gaussian's −165.
	SDEEvery int
	// SDELogStd is the initial log standard deviation of every entry of the
	// noise matrix with GSDE. Zero takes −2.
	SDELogStd float64
}

// Iteration reports the progress after one rollout and its update.
type Iteration struct {
	// Index counts the updates from 1.
	Index int
	// Steps is the number of environment steps so far.
	Steps int
	// Episodes is the number of episodes that finished in this rollout.
	Episodes int
	// MeanReturn is the mean return of the episodes that finished in this
	// rollout, NaN when none did.
	MeanReturn float64
	// Entropy is the mean entropy of the policy over the rollout's states, in
	// nats, measured before the update.
	Entropy float64
	// KL is the mean approximate KL divergence between the policy after the
	// update and before it.
	KL float64
	// Epochs is the number of passes made over the rollout.
	Epochs int
	// Cost is the mean cost of the episodes that finished in this rollout, NaN
	// when none did. It is zero without a Constraint; with Constraints it is the
	// first cost.
	Cost float64
	// Lambda is the Lagrange multiplier after this update; zero without a
	// Constraint; with Constraints the first one.
	Lambda float64
	// Costs and Lambdas hold the mean cost and the multiplier of every
	// constraint, in order; nil without one.
	Costs, Lambdas []float64
	// Intrinsic is the mean intrinsic reward per step of this rollout; zero
	// without Config.Intrinsic.
	Intrinsic float64
}

// Result is the outcome of a run.
type Result struct {
	// Actor maps an observation to the probabilities of the actions (act with
	// Greedy), to the mean and the spread of a Gaussian for continuous actions
	// (act with Mean), or to one block of logits per dimension for multi-discrete
	// actions (act with MultiGreedy).
	Actor *nn.Network
	// Critic maps an observation to its value estimate.
	Critic *nn.Network
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Lambda is the Lagrange multiplier at the end of the run; zero without a
	// Constraint; with Constraints the first one.
	Lambda float64
	// Lambdas holds the multiplier of every constraint at the end of the run;
	// nil without one.
	Lambdas []float64
	// SDELogStd holds the learned log standard deviations of the state-dependent
	// noise with Config.GSDE: one row per feature of the actor's last hidden
	// layer, one column per action dimension. Nil without GSDE.
	SDELogStd [][]float64

	space space.Space                // the action space, for Policy
	mask  func(obs []float64) []bool // Config.ActionMask, for Policy
}

// Train runs the configured algorithm on e and returns the trained networks.
// cfg.Progress, when not nil, is called after every update. The action space is
// either discrete, with a softmax policy over the actions, or a Box, with a
// Gaussian policy whose mean and log standard deviation are learned; the
// sampled actions are clipped to the bounds of the Box before they are given to
// the environment. ctx is checked before every rollout.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	return run(ctx, e, cfg, nil)
}

// Resume continues a run from a checkpoint taken by an earlier run with the same
// environment, Method and action space. The networks, the optimizers, the random
// sources, the counters, the returns and, when the environment has a snapshot,
// the episode in progress are restored, so the continued run makes the same
// updates an uninterrupted run would have made, provided the environment is
// deterministic given its state. The total number of steps is cfg.TotalSteps,
// as in Train; a checkpoint at or beyond it returns the restored networks at
// once.
//
// Without an environment snapshot the episode in progress is discarded and a
// new one starts, so the returns after the resume differ from an uninterrupted
// run. The normalization statistics of [env.NormalizeObs] are not in the
// checkpoint; restore them separately.
func Resume(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("pg: Resume needs a checkpoint; use Train to start a run without one")
	}
	return run(ctx, e, cfg, from)
}

// run is the body of Train and Resume. With from nil it starts a run; otherwise
// it restores the state of from.
func run(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if e == nil {
		return nil, errors.New("pg: Train needs an environment; pass the environment to learn in")
	}
	var (
		nActs int   // number of discrete actions; 0 for a Box or a multi-discrete space
		dim   int   // dimension of a Box action; 0 for a discrete one
		sizes []int // choices of each dimension of a multi-discrete action; nil otherwise
		lo    []float64
		hi    []float64
	)
	switch sp := e.ActionSpace().(type) {
	case space.Discrete:
		nActs = sp.N()
	case space.Box:
		dim = sp.Dim()
		lo, hi = sp.Low(), sp.High()
	case space.MultiDiscrete:
		sizes = sp.Sizes()
	default:
		return nil, fmt.Errorf("pg: the action space must be discrete, multi-discrete or a Box, got %T", e.ActionSpace())
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if cfg.GSDE && dim == 0 {
		return nil, errors.New("pg: GSDE needs a Box action space; it is the noise of a Gaussian policy")
	}
	if cfg.ActionMask != nil && dim != 0 {
		return nil, errors.New("pg: ActionMask needs a discrete action space; a Box has no actions to mask")
	}
	var lastCosts func() []float64
	if cfg.Constraint != nil {
		r, ok := e.(env.CostReporter)
		if !ok {
			return nil, errors.New("pg: Constraint needs an environment that reports a cost; wrap it with env.WithCost")
		}
		lastCosts = func() []float64 { return []float64{r.LastCost()} }
	}
	if len(cfg.Constraints) > 0 {
		r, ok := e.(env.CostsReporter)
		if !ok {
			return nil, errors.New("pg: Constraints needs an environment that reports several costs; wrap it with env.WithCosts")
		}
		if r.Costs() != len(cfg.Constraints) {
			return nil, fmt.Errorf("pg: %d Constraints for an environment that reports %d costs; give one constraint per cost", len(cfg.Constraints), r.Costs())
		}
		lastCosts = r.LastCosts
	}
	var reporter env.IntrinsicReporter
	if cfg.Intrinsic != nil {
		r, ok := e.(env.IntrinsicReporter)
		if !ok {
			return nil, errors.New("pg: Intrinsic needs an environment that reports an intrinsic reward; wrap it with rnd.WrapIntrinsic")
		}
		if from != nil {
			return nil, errors.New("pg: Intrinsic does not support a resume from a checkpoint yet")
		}
		reporter = r
	}

	envSrc := rand.NewPCG(cfg.Seed, 101)
	netSrc := rand.NewPCG(cfg.Seed, 202)
	batchSrc := rand.NewPCG(cfg.Seed, 303)
	envRng := rand.New(envSrc)
	netRng := rand.New(netSrc)
	batchRng := rand.New(batchSrc)

	var (
		obs           []float64
		actor, critic *nn.Network
		res           *Result
		vn            valueScale // the critic's outputs are in these units
		update        = 1
		actorStep     nn.Step
		criticStep    nn.Step
		episodeReturn float64
		lg            *costSet   // nil without a constraint
		sde           *sdeState  // nil without GSDE
		in            *intrinsic // nil without Intrinsic
	)
	if from == nil {
		obs, err = e.Reset(envRng)
		if err != nil {
			return nil, fmt.Errorf("pg: reset: %w", err)
		}
		if sizes != nil {
			actor, err = newMultiActor(len(obs), sizes, cfg.Hidden, netRng)
		} else if dim == 0 {
			actor, err = newActor(len(obs), nActs, cfg.Hidden, netRng)
		} else if cfg.GSDE {
			actor, err = newMeanActor(len(obs), dim, cfg.Hidden, netRng)
		} else {
			actor, err = newGaussianActor(len(obs), dim, cfg.Hidden, netRng)
		}
		if err != nil {
			return nil, fmt.Errorf("pg: policy: %w", err)
		}
		if cfg.GSDE {
			sde = newSDE(sdeBody(actor).OutputSize(), dim, cfg.SDELogStd)
		}
		critic, err = newCritic(len(obs), cfg.Hidden, netRng)
		if err != nil {
			return nil, fmt.Errorf("pg: critic: %w", err)
		}
		res = &Result{Actor: actor, Critic: critic}
		vn = valueScale{mean: 0, std: 1}
		actorStep = nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
		criticStep = nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
		if cs := cfg.constraints(); cs != nil {
			lg = &costSet{last: lastCosts}
			for _, c := range cs {
				costCritic, err := newCritic(len(obs), cfg.Hidden, netRng)
				if err != nil {
					return nil, fmt.Errorf("pg: cost critic: %w", err)
				}
				lg.terms = append(lg.terms, newLagrange(c, costCritic, nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}))
			}
		}
		if cfg.Intrinsic != nil {
			intCritic, err := newCritic(len(obs), cfg.Hidden, netRng)
			if err != nil {
				return nil, fmt.Errorf("pg: intrinsic critic: %w", err)
			}
			in = &intrinsic{cfg: *cfg.Intrinsic, rep: reporter, critic: intCritic,
				step: nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}}
		}
	} else {
		obs, res, vn, update, episodeReturn, actorStep, criticStep, err = restoreRun(e, cfg, nActs, dim, sizes, from, envSrc, netSrc, batchSrc, netRng)
		if err != nil {
			return nil, err
		}
		actor, critic = res.Actor, res.Critic
		lg, err = restoreConstraint(cfg, from, netRng)
		if err != nil {
			return nil, err
		}
		if lg != nil {
			lg.last = lastCosts
		}
		sde, err = restoreGSDE(cfg, from, actor, dim)
		if err != nil {
			return nil, err
		}
		if sde != nil {
			res.SDELogStd = sde.LogStd()
		}
		if lg != nil {
			res.Lambdas = lg.lambdas() // a resume at the end of the run trains nothing more
			res.Lambda = res.Lambdas[0]
		}
		if obs == nil { // no environment snapshot: the episode in progress starts again
			obs, err = e.Reset(envRng)
			if err != nil {
				return nil, fmt.Errorf("pg: reset: %w", err)
			}
		}
	}

	res.space, res.mask = e.ActionSpace(), cfg.ActionMask

	var buf rollout.Buffer
	var masks [][]bool       // the mask of each step of the rollout; nil without ActionMask
	pred := infer.NewCache() // the rollout's predictions, without allocating
	for ; res.Steps < cfg.TotalSteps; update++ {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		buf.Reset()
		if lg != nil {
			lg.reset()
		}
		masks = masks[:0]
		var finished []float64
		var body *nn.Network // with GSDE: the actor's features
		if sde != nil {
			body = sdeBody(actor)
			sde.resample(envRng)
		}
		for buf.Len() < cfg.Rollout && res.Steps < cfg.TotalSteps {
			if sde != nil && cfg.SDEEvery > 0 && buf.Len() > 0 && buf.Len()%cfg.SDEEvery == 0 {
				sde.resample(envRng)
			}
			y, err := pred.Predict(actor, obs)
			if err != nil {
				return res, err
			}
			valueOut, err := pred.Predict(critic, obs)
			if err != nil {
				return res, err
			}
			value := vn.unscale(valueOut[0]) // read now: the next critic call reuses the buffer
			var costValues []float64
			if lg != nil {
				costValues, err = lg.values(pred, obs)
				if err != nil {
					return res, err
				}
			}
			intValue := 0.0
			if in != nil {
				intValue, err = in.value(pred, obs)
				if err != nil {
					return res, err
				}
			}
			step := rollout.Step{Obs: obs}
			var envAction []float64
			var m []bool
			if sizes != nil {
				v := make([]float64, len(sizes))
				p := blockSoftmax(y, sizes, nil)
				if cfg.ActionMask != nil {
					m = cfg.ActionMask(obs)
					if err := checkBlockMask(m, sizes); err != nil {
						return res, err
					}
					p = maskBlocks(p, sizes, m)
				}
				lp, off := 0.0, 0
				for k, n := range sizes {
					a := sample(envRng, p[off:off+n])
					v[k] = float64(a)
					lp += logp(p[off:off+n], a)
					off += n
				}
				step.Vector = v
				step.LogProb = lp
				envAction = append([]float64(nil), v...)
			} else if dim == 0 {
				probs := y
				if cfg.ActionMask != nil {
					m = cfg.ActionMask(obs)
					if err := mask.Check(m, nActs); err != nil {
						return res, fmt.Errorf("pg: %w", err)
					}
					probs = mask.Renormalize(y, m)
				}
				a := sample(envRng, probs)
				step.Action = a
				step.LogProb = logp(probs, a)
				envAction = []float64{float64(a)}
			} else if sde != nil {
				z, err := body.Predict(obs)
				if err != nil {
					return res, err
				}
				v := sde.sample(y, z)
				envAction = make([]float64, dim)
				for j := range dim {
					envAction[j] = math.Min(math.Max(v[j], lo[j]), hi[j])
				}
				step.Vector = v
				step.LogProb = sde.logp(y, v, z)
			} else {
				v := make([]float64, dim)
				envAction = make([]float64, dim)
				for j := range dim {
					v[j] = y[j] + math.Exp(clampLogStd(y[dim+j]))*envRng.NormFloat64()
					envAction[j] = math.Min(math.Max(v[j], lo[j]), hi[j])
				}
				step.Vector = v
				step.LogProb = gaussianLogp(y, v, dim)
			}
			st, err := e.Step(envAction)
			if err != nil {
				return res, fmt.Errorf("pg: step: %w", err)
			}
			res.Steps++
			episodeReturn += st.Reward
			var stepCosts []float64
			if lg != nil {
				stepCosts = lg.last()
			}

			nextValue := 0.0
			if !st.Terminated {
				next, err := pred.Predict(critic, st.Observation)
				if err != nil {
					return res, err
				}
				nextValue = vn.unscale(next[0])
			}
			var nextCosts []float64
			if lg != nil && !st.Terminated {
				nextCosts, err = lg.values(pred, st.Observation)
				if err != nil {
					return res, err
				}
			}
			step.Reward = st.Reward
			step.Value = value
			step.NextValue = nextValue
			step.Done = st.Done()
			if err := buf.Add(step); err != nil {
				return res, err
			}
			if lg != nil {
				if err := lg.add(step, stepCosts, costValues, nextCosts, st.Done()); err != nil {
					return res, err
				}
			}
			if in != nil {
				nextInt := 0.0
				if !in.cfg.Episodic || !st.Terminated {
					if nextInt, err = in.value(pred, st.Observation); err != nil {
						return res, err
					}
				}
				if err := in.add(step, in.rep.LastIntrinsic(), intValue, nextInt, st.Done()); err != nil {
					return res, err
				}
			}
			if cfg.ActionMask != nil {
				masks = append(masks, m)
			}
			if st.Done() {
				res.Returns = append(res.Returns, episodeReturn)
				finished = append(finished, episodeReturn)
				episodeReturn = 0
				obs, err = e.Reset(envRng)
				if err != nil {
					return res, fmt.Errorf("pg: reset: %w", err)
				}
			} else {
				obs = st.Observation
			}
		}

		adv, err := buf.GAE(cfg.Gamma, cfg.Lambda)
		if err != nil {
			return res, err
		}
		if lg != nil {
			if err := lg.combine(cfg.Gamma, cfg.Lambda, adv.Advantage); err != nil {
				return res, err
			}
		}
		var intMean float64
		if in != nil {
			if intMean, err = in.combine(cfg.Lambda, adv.Advantage); err != nil {
				return res, err
			}
		}
		rollout.Normalize(adv.Advantage)
		beta := cfg.entropyAt(res.Steps)
		h := &polHead{steps: buf.Steps(), adv: adv.Advantage, method: cfg.Method, eps: cfg.ClipEpsilon, dim: dim, blocks: sizes, masks: masks}
		if sde != nil {
			h.sde, h.body = sde, body
		}
		targets := adv.Return
		if cfg.NormalizeValues {
			vn = newValueScale(adv.Return)
			targets = vn.scaleAll(adv.Return)
		}
		entropyMean, kl, epochs, err := optimize(cfg, beta, h, targets, actor, critic, actorStep, criticStep, batchRng)
		if err != nil {
			return res, err
		}
		if sde != nil {
			res.SDELogStd = sde.LogStd()
		}
		var costMean float64
		var costMeans []float64
		if lg != nil {
			if err := lg.fit(cfg.Epochs, cfg.MiniBatch, batchRng); err != nil {
				return res, err
			}
			costMeans = lg.dual()
			res.Lambdas = lg.lambdas()
			costMean, res.Lambda = costMeans[0], res.Lambdas[0]
		}
		if in != nil {
			if err := in.fit(cfg.Epochs, cfg.MiniBatch, batchRng); err != nil {
				return res, err
			}
		}
		if cfg.Progress != nil {
			cfg.Progress(Iteration{
				Index:      update,
				Steps:      res.Steps,
				Episodes:   len(finished),
				MeanReturn: mean(finished),
				Entropy:    entropyMean,
				KL:         kl,
				Epochs:     epochs,
				Cost:       costMean,
				Lambda:     res.Lambda,
				Costs:      costMeans,
				Lambdas:    slices.Clone(res.Lambdas),
				Intrinsic:  intMean,
			})
		}
		if cfg.CheckpointEvery > 0 && update%cfg.CheckpointEvery == 0 {
			cp, err := (&runState{
				cfg: cfg, actions: nActs, dim: dim, sizes: sizes, obs: obs, episodeReturn: episodeReturn, res: res,
				vn: vn, update: update, actorStep: actorStep, criticStep: criticStep,
				envSrc: envSrc, netSrc: netSrc, batchSrc: batchSrc, e: e, lg: lg, sde: sde,
			}).checkpoint()
			if err != nil {
				return res, err
			}
			if err := cfg.OnCheckpoint(cp); err != nil {
				return res, fmt.Errorf("pg: checkpoint: %w", err)
			}
		}
	}
	return res, nil
}

// withDefaults fills in the defaults and checks the values.
func (c Config) withDefaults() (Config, error) {
	if c.Method != PPO && c.Method != A2C && c.Method != TRPO {
		return c, errors.New("pg: Method must be PPO, A2C or TRPO; there is no default, set Method explicitly")
	}
	if c.TotalSteps <= 0 {
		return c, errors.New("pg: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Rollout == 0 {
		c.Rollout = 1024
		if c.Method == A2C {
			c.Rollout = 256
		}
	}
	if c.Rollout < 1 {
		return c, errors.New("pg: Rollout must be positive; the steps collected per update, 2048 is a common choice")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if c.Lambda == 0 {
		c.Lambda = 0.95
	}
	if c.GSDE && c.Method == TRPO {
		return c, errors.New("pg: GSDE needs Method PPO or A2C; the trust region of TRPO covers the network's outputs, not the noise parameters")
	}
	if c.SDEEvery < -1 || ((c.SDEEvery != 0 || c.SDELogStd != 0) && !c.GSDE) {
		return c, errors.New("pg: SDEEvery and SDELogStd need GSDE, and SDEEvery must be positive, −1 for one draw per rollout or 0 for the default 8")
	}
	if c.GSDE {
		if c.SDEEvery == 0 {
			c.SDEEvery = 8
		}
		if c.SDELogStd == 0 {
			c.SDELogStd = -2
		}
		if !(c.SDELogStd >= logStdMin && c.SDELogStd <= logStdMax) {
			return c, fmt.Errorf("pg: SDELogStd %v outside [%v, %v]; −2 is the default", c.SDELogStd, logStdMin, logStdMax)
		}
	}
	if c.Constraint != nil {
		if len(c.Constraints) > 0 {
			return c, errors.New("pg: set Constraint for one cost or Constraints for several, not both")
		}
		cc, err := c.Constraint.withDefaults()
		if err != nil {
			return c, err
		}
		c.Constraint = &cc
	}
	if len(c.Constraints) > 0 {
		cs := make([]Constraint, len(c.Constraints))
		for k, con := range c.Constraints {
			cc, err := con.withDefaults()
			if err != nil {
				return c, fmt.Errorf("pg: Constraints[%d]: %w", k, err)
			}
			cs[k] = cc
		}
		c.Constraints = cs
	}
	if c.Intrinsic != nil {
		ic, err := c.Intrinsic.withDefaults()
		if err != nil {
			return c, err
		}
		c.Intrinsic = &ic
		if c.CheckpointEvery > 0 {
			return c, errors.New("pg: Intrinsic does not support checkpoints yet; set CheckpointEvery to zero")
		}
	}
	if c.CheckpointEvery < 0 {
		return c, errors.New("pg: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if c.CheckpointEvery > 0 && c.OnCheckpoint == nil {
		return c, errors.New("pg: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) || !(c.Lambda >= 0 && c.Lambda <= 1) {
		return c, errors.New("pg: Gamma must be in (0, 1] and Lambda in [0, 1]; 0.99 and 0.95 are the usual values")
	}
	if c.LearningRate == 0 {
		c.LearningRate = 3e-4
	}
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return c, errors.New("pg: LearningRate must be positive and finite; set it explicitly, the value depends on the task")
	}
	if c.Epochs == 0 {
		c.Epochs = 10
	}
	if c.Method == A2C {
		c.Epochs = 1
	}
	if c.MiniBatch == 0 {
		c.MiniBatch = 64
	}
	if c.Method == A2C {
		c.MiniBatch = c.Rollout
	}
	if c.ClipEpsilon == 0 {
		c.ClipEpsilon = 0.2
	}
	if c.TargetKL == 0 {
		c.TargetKL = 0.02
	}
	if c.EntropyCoef == 0 {
		c.EntropyCoef = 0.01
	}
	if c.EntropyCoef < 0 {
		c.EntropyCoef = 0
	}
	if c.EntropyCoefEnd < 0 {
		c.EntropyCoefEnd = 0
	}
	if c.MaxGradNorm == 0 {
		c.MaxGradNorm = 0.5
	}
	if c.MaxKL == 0 {
		c.MaxKL = 0.01
	}
	if c.Method == TRPO && (!(c.MaxKL > 0) || math.IsInf(c.MaxKL, 0)) {
		return c, errors.New("pg: MaxKL must be positive and finite; 0.01 is the default for TRPO")
	}
	if c.Epochs < 1 || c.MiniBatch < 1 {
		return c, errors.New("pg: Epochs and MiniBatch must be positive; the number of passes over a rollout and the batch size per update")
	}
	if c.Method == PPO && !(c.ClipEpsilon > 0 && c.ClipEpsilon < 1) {
		return c, errors.New("pg: ClipEpsilon must be in (0, 1); 0.2 is the usual PPO value")
	}
	return c, nil
}

// entropyAt returns the entropy weight after the given number of steps.
func (c Config) entropyAt(steps int) float64 {
	if c.EntropyCoefEnd == 0 {
		return c.EntropyCoef
	}
	frac := math.Min(1, float64(steps)/float64(c.TotalSteps))
	return c.EntropyCoef + frac*(c.EntropyCoefEnd-c.EntropyCoef)
}

// sample draws an action with the probabilities p.
func sample(rng *rand.Rand, p []float64) int {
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

func mean(v []float64) float64 {
	if len(v) == 0 {
		return math.NaN()
	}
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// valueScale maps the critic's outputs to returns: return = output·std + mean.
// The identity, mean 0 and std 1, unless Config.NormalizeValues is set.
type valueScale struct {
	mean, std float64
}

// newValueScale returns the scale that puts returns at zero mean and unit
// standard deviation. A constant set of returns keeps std 1.
func newValueScale(returns []float64) valueScale {
	if len(returns) == 0 {
		return valueScale{std: 1}
	}
	mean := 0.0
	for _, r := range returns {
		mean += r
	}
	mean /= float64(len(returns))
	variance := 0.0
	for _, r := range returns {
		variance += (r - mean) * (r - mean)
	}
	std := math.Sqrt(variance / float64(len(returns)))
	if !(std > 1e-8) {
		std = 1
	}
	return valueScale{mean: mean, std: std}
}

// unscale maps a critic output to a return.
func (v valueScale) unscale(out float64) float64 {
	return out*v.std + v.mean
}

// scaleAll maps returns to critic targets.
func (v valueScale) scaleAll(returns []float64) []float64 {
	out := make([]float64, len(returns))
	for i, r := range returns {
		out[i] = (r - v.mean) / v.std
	}
	return out
}
