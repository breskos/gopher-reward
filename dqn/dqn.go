// Package dqn trains a value network for discrete actions with deep Q-learning:
// a replay buffer of past transitions, a target network that changes slowly,
// and optionally the double estimate of the target, n-step returns, dueling
// heads, distributional values (quantiles or a categorical distribution) and
// noisy networks.
//
// The standard network maps an observation to one Q-value per action. Its update
// is the gradient of the (Huber) loss on the Q-value of the action that was
// taken, given to gopher-learn as nn.Network.TrainBatchGradient. The variants
// use a trunk network and a linear head, which are trained the same way; when
// the run ends, the variant is folded into one network with one output per
// action, so Result.Q is an ordinary network for every configuration but the
// categorical one, whose value function is Result.Categorical.
//
// The replay buffer is a transition.Log, so the transitions are the same ones
// the evaluation and the off-policy estimators read.
//
// A run is a pure function of its seed.
package dqn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/mask"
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

// Config configures a run. TotalSteps is required; every other zero field takes
// the default given below.
type Config struct {
	// TotalSteps is the number of environment steps; required.
	TotalSteps int
	// Hidden holds the neurons of each hidden layer. Default {64, 64}. The
	// variants (Dueling, Quantiles, Atoms, Noisy) need at least one hidden layer.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// LearningRate is the Adam step size. Default 1e-3.
	LearningRate float64
	// BufferSize is the number of transitions the replay buffer keeps. Default
	// 50,000.
	BufferSize int
	// BatchSize is the number of transitions per update. Default 64.
	BatchSize int
	// NSteps is the length of the returns stored in the replay buffer: the target
	// of a transition is the discounted sum of NSteps rewards and the value of
	// the state NSteps later. Default 1, the usual one-step target. Transitions
	// of a truncated episode whose last window is incomplete are not stored; a
	// terminated episode ends every window at its terminal state, as usual.
	NSteps int
	// Relabel, when set, is called at the end of every episode with the
	// episode's transitions in order, one per step. The transitions it returns
	// are stored in the replay buffer as one-step transitions, after the episode's
	// own. Hindsight experience replay uses it (see package her). It needs
	// NSteps 1: relabelled transitions are not a sequence, so they have no n-step
	// returns.
	Relabel func(episode []transition.Transition) []transition.Transition
	// Prioritized samples the replay buffer in proportion to the size of the
	// TD errors, so that the transitions the network gets wrong are replayed
	// more often, and corrects the bias with importance weights. The
	// importance weights are annealed from PriorityBeta to 1 over TotalSteps.
	Prioritized bool
	// PriorityAlpha sets how strongly the priorities follow the errors: zero
	// is uniform sampling, one is proportional. Default 0.6. It is used only
	// with Prioritized.
	PriorityAlpha float64
	// PriorityBeta is the importance-weight exponent at the start of training.
	// Default 0.4. It is used only with Prioritized.
	PriorityBeta float64
	// Warmup is the number of steps before the first update. Default 1000.
	Warmup int
	// TargetEvery copies the online network into the target network every
	// this many updates. Default 500. Ignored when Tau is set.
	TargetEvery int
	// Tau, when set, moves the target network a share Tau towards
	// the online network after every update instead of copying it. Typical
	// values are 0.005 to 0.01.
	Tau float64
	// Double selects the double estimate of the target (Double DQN).
	Double bool
	// Huber is the threshold of the Huber loss on the TD error. Zero and negative
	// values use the squared error, the default: on cart-pole it learned better
	// than every threshold tried (see docs/dqn.md).
	Huber float64
	// EpsilonStart and EpsilonEnd bound the exploration rate, which decays
	// linearly over EpsilonSteps. Defaults 1, 0.05 and 10,000 steps. Noisy
	// networks explore with their noise instead and ignore these fields.
	EpsilonStart, EpsilonEnd float64
	EpsilonSteps             int
	// MaxGradNorm clips the overall gradient norm of each update. Default 10.
	MaxGradNorm float64
	// Dueling splits the head into a state value and an advantage per action,
	// Q(s,a) = V(s) + A(s,a) − mean over a of A(s,·) (Wang et al., 2016).
	Dueling bool
	// Quantiles, when above one, learns the distribution of the return with
	// that many quantiles per action (QR-DQN, Dabney et al., 2018) and acts on
	// its mean. The quantile Huber loss has threshold 1. Zero or one learns the
	// expected value.
	Quantiles int
	// Atoms, when above one, learns the distribution of the return as a
	// categorical distribution over that many atoms, evenly spaced from VMin to
	// VMax (C51, Bellemare et al., 2017; 51 is the value of the paper), and acts on
	// its expectation. The target distribution is projected onto the atoms, and
	// the loss is the cross-entropy; with Prioritized the priority is the
	// Kullback-Leibler divergence, as in the Rainbow paper. It cannot be combined
	// with Quantiles. The value function is Result.Categorical; Result.Q is nil.
	Atoms int
	// VMin and VMax bound the support of Atoms; both are required with Atoms. Set
	// them to the smallest and largest discounted return the task can have:
	// returns outside are clipped to the nearest atom.
	VMin, VMax float64
	// Noisy replaces the ε-greedy exploration by noisy linear output layers
	// with learned noise (Fortunato et al., 2018): the weights of the head are
	// the mean plus the standard deviation times factorised Gaussian noise, which
	// is resampled for every action and every update. The noise is off for
	// Greedy and for the network in Result.Q.
	Noisy bool
	// NoisySigma is the initial scale of the noise. Default 0.5 (the value of
	// the paper). It is used only with Noisy.
	NoisySigma float64
	// KeepBest returns the best network seen during training instead of the last
	// one. Every CheckEvery steps the greedy policy is scored on CheckEpisodes
	// episodes of CheckEnv, a separate environment, and the best score wins;
	// the first of equal scores is kept. Training is not changed by the checks
	// except through the environment they use, so the same seed gives the same
	// training. Cart-pole runs often reach the maximum and then collapse; this
	// returns the network from before the collapse.
	KeepBest bool
	// CheckEvery is the number of steps between two checks. Default 5,000.
	CheckEvery int
	// CheckEpisodes is the number of episodes of each check. Default 10.
	CheckEpisodes int
	// CheckEnv returns the environment for the checks. Required with KeepBest.
	// It must be a fresh environment, not the one being trained, which the
	// checks would otherwise reset.
	CheckEnv func() env.Env
	// ActionMask returns for an observation which actions are allowed: true for
	// each allowed action. Forbidden actions are never played, neither by
	// exploration nor by the greedy choice, and they are excluded from the
	// maximum over the next state's actions. Nil allows every action. Evaluate
	// the trained network with MaskedGreedy and the same mask.
	ActionMask func(obs []float64) []bool
	// Seed drives the environment, the exploration, the initialization and the
	// sampling of the replay buffer.
	Seed uint64
	// CheckpointEvery, when positive, takes a checkpoint every that many steps
	// and passes it to OnCheckpoint. Zero takes none.
	CheckpointEvery int
	// OnCheckpoint receives each checkpoint of Train; a non-nil error stops the
	// run. Train needs it when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
	// OnBranchCheckpoint receives each checkpoint of TrainBranching; a non-nil
	// error stops the run. TrainBranching needs it when CheckpointEvery is
	// positive.
	OnBranchCheckpoint func(*BranchCheckpoint) error
	// Progress, when not nil, is called after every finished training
	// episode. It runs on the training goroutine; a slow callback slows the
	// run.
	Progress func(Episode)
}

// Result is the outcome of a run.
type Result struct {
	// Q maps an observation to the Q-value of every action. Every variant but
	// Atoms is folded into this one network, so Greedy works on it; Policy returns
	// the policy to deploy. It is nil with Atoms.
	Q *nn.Network
	// Categorical is the value function of a run with Atoms; nil otherwise.
	// Greedy works on it as on Q.
	Categorical *Categorical
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Updates is the number of gradient updates made.
	Updates int
	// BestScore and BestStep are the score and the step of the network in Q when
	// KeepBest is set; both are zero otherwise.
	BestScore float64
	BestStep  int

	mask func(obs []float64) []bool // Config.ActionMask, for Policy
}

// pending is one step of an n-step window that has not been stored yet.
type pending struct {
	state  []float64
	action int
	reward float64
}

// Train learns Q on e and returns the network. The environment must have a
// discrete action space. ctx is checked before every step.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	if e == nil {
		return nil, errors.New("dqn: Train needs an environment; pass the environment to learn in")
	}
	return run(ctx, e, cfg, nil)
}

// Resume continues a run from a checkpoint taken by an earlier run with the same
// environment and configuration. The networks, the optimizers, the replay
// buffer, the random sources and the counters are restored, so the continued
// run makes the same steps and updates an uninterrupted run would make, provided
// the environment has a snapshot (see [Checkpoint.HasEnvState]); without one the
// episode in progress is replaced by a new one.
func Resume(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("dqn: Resume needs a checkpoint; use Train to start a run without one")
	}
	return run(ctx, e, cfg, from)
}

func run(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	d, ok := e.ActionSpace().(space.Discrete)
	if !ok {
		return nil, errors.New("dqn: the action space must be discrete; for continuous actions use sac or td3")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if cfg.CheckpointEvery > 0 && cfg.OnCheckpoint == nil {
		return nil, errors.New("dqn: Train needs OnCheckpoint when CheckpointEvery is positive; OnBranchCheckpoint is for TrainBranching")
	}

	envSrc := rand.NewPCG(cfg.Seed, 11)
	netSrc := rand.NewPCG(cfg.Seed, 22)
	exploreSrc := rand.NewPCG(cfg.Seed, 33)
	batchSrc := rand.NewPCG(cfg.Seed, 44)
	envRng := rand.New(envSrc)
	netRng := rand.New(netSrc)
	exploreRng := rand.New(exploreSrc)
	batchRng := rand.New(batchSrc)

	var (
		obs        []float64
		q, target  learner
		buffer     *replay
		step       nn.Step
		res        *Result
		best       learner
		bestScore  = math.Inf(-1)
		window     []pending
		episodeLog []transition.Transition // the episode's steps, for Relabel only
		episodeRet float64
		lastCP     = -1 // the step of the last checkpoint, so that a resume does not write it again
	)
	gammaN := math.Pow(cfg.Gamma, float64(cfg.NSteps))
	if from == nil {
		obs, err = e.Reset(envRng)
		if err != nil {
			return nil, fmt.Errorf("dqn: reset: %w", err)
		}
		q, err = newLearner(cfg, len(obs), d.N(), netRng)
		if err != nil {
			return nil, err
		}
		target = q.clone()
		buffer, err = newReplay(cfg.BufferSize, cfg.Prioritized, cfg.PriorityAlpha)
		if err != nil {
			return nil, err
		}
		step = nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
		res = &Result{}
	} else {
		rs, err := from.restore(e, cfg, d.N(), runState{envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc, netRng: netRng, e: e})
		if err != nil {
			return nil, err
		}
		obs, q, target, buffer, step, res = rs.obs, rs.q, rs.target, rs.buffer, rs.step, rs.res
		best, bestScore, window, episodeLog, episodeRet = rs.best, rs.bestScore, rs.window, rs.episodeLog, rs.episodeReturn
		lastCP = from.Steps
		if obs == nil { // no environment snapshot: the episode in progress starts again
			obs, err = e.Reset(envRng)
			if err != nil {
				return nil, fmt.Errorf("dqn: reset: %w", err)
			}
			episodeRet, window, episodeLog = 0, nil, nil
		}
	}
	episodeReturn := episodeRet
	allowed := func(obs []float64) ([]bool, error) {
		if cfg.ActionMask == nil {
			return nil, nil
		}
		m := cfg.ActionMask(obs)
		return m, mask.Check(m, d.N())
	}
	finish := func(err error) (*Result, error) {
		if cfg.KeepBest && best == nil {
			// No check ran: the run is shorter than CheckEvery after warm-up.
			best = q.clone()
		}
		src := q
		if cfg.KeepBest {
			src = best
		}
		res.mask = cfg.ActionMask
		if n, ok := src.(*netLearner); ok && n.shape.support != nil {
			res.Categorical = n.categorical()
			return res, err
		}
		net, exportErr := src.export()
		if exportErr != nil {
			return res, errors.Join(err, exportErr)
		}
		res.Q = net
		return res, err
	}

	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return finish(err)
		}
		if cfg.CheckpointEvery > 0 && res.Steps > 0 && res.Steps != lastCP && res.Steps%cfg.CheckpointEvery == 0 {
			cp, err := (runState{
				obs: obs, q: q, target: target, buffer: buffer, step: step, res: res, best: best,
				bestScore: bestScore, episodeReturn: episodeReturn, window: window, episodeLog: episodeLog,
				envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc, netRng: netRng, e: e,
			}).checkpoint()
			if err != nil {
				return finish(err)
			}
			if err := cfg.OnCheckpoint(cp); err != nil {
				return finish(fmt.Errorf("dqn: checkpoint: %w", err))
			}
			lastCP = res.Steps
		}
		m, err := allowed(obs)
		if err != nil {
			return finish(err)
		}
		var a int
		if cfg.Noisy {
			a, err = q.noisyAct(obs, m, exploreRng)
			if err != nil {
				return finish(err)
			}
		} else {
			eps := cfg.epsilon(res.Steps)
			if exploreRng.Float64() < eps {
				a = mask.Random(exploreRng, m, d.N())
			} else {
				a, err = q.greedy(obs, m)
				if err != nil {
					return finish(err)
				}
			}
		}

		st, err := e.Step([]float64{float64(a)})
		if err != nil {
			return finish(fmt.Errorf("dqn: step: %w", err))
		}
		res.Steps++
		episodeReturn += st.Reward
		window, err = storeStep(buffer, window, cfg, obs, a, st, gammaN)
		if err != nil {
			return finish(err)
		}
		if cfg.Relabel != nil {
			episodeLog = append(episodeLog, transition.Transition{
				State: slices.Clone(obs), Action: []float64{float64(a)}, Reward: st.Reward,
				NextState: slices.Clone(st.Observation), Done: st.Terminated, Probability: 1,
			})
		}

		if st.Done() {
			res.Returns = append(res.Returns, episodeReturn)
			if cfg.Progress != nil {
				cfg.Progress(Episode{Index: len(res.Returns), Steps: res.Steps, Return: episodeReturn})
			}
			episodeReturn = 0
			if cfg.Relabel != nil {
				if err := storeRelabelled(buffer, cfg, episodeLog); err != nil {
					return finish(err)
				}
				episodeLog = episodeLog[:0]
			}
			obs, err = e.Reset(envRng)
			if err != nil {
				return finish(fmt.Errorf("dqn: reset: %w", err))
			}
		} else {
			obs = st.Observation
		}

		if res.Steps < cfg.Warmup || buffer.Len() < cfg.BatchSize {
			continue
		}
		batch, slots, weights, err := buffer.sample(batchRng, cfg.BatchSize, cfg.priorityBeta(res.Steps))
		if err != nil {
			return finish(fmt.Errorf("dqn: sample: %w", err))
		}
		errs, err := q.learn(batch, weights, target, learnParams{
			gamma: gammaN, step: step, rng: batchRng, double: cfg.Double, huber: cfg.Huber,
			mask: cfg.ActionMask,
		})
		if err != nil {
			return finish(err)
		}
		if err := buffer.updatePriorities(slots, errs); err != nil {
			return finish(err)
		}
		res.Updates++
		if cfg.Tau > 0 {
			if err := target.blend(q, cfg.Tau); err != nil {
				return finish(err)
			}
		} else if res.Updates%cfg.TargetEvery == 0 {
			target = q.clone()
		}
		if cfg.KeepBest && res.Steps%cfg.CheckEvery == 0 {
			score, err := checkScore(ctx, q, cfg)
			if err != nil {
				return finish(err)
			}
			if score > bestScore {
				bestScore, best = score, q.clone()
				res.BestScore, res.BestStep = score, res.Steps
			}
		}
	}
	return finish(nil)
}

// storeRelabelled stores the transitions that Relabel returns for an episode as
// one-step transitions.
func storeRelabelled(buffer *replay, cfg Config, episode []transition.Transition) error {
	for _, t := range cfg.Relabel(episode) {
		if len(t.Action) != 1 {
			return fmt.Errorf("dqn: relabelled transition has %d action values, want one action index", len(t.Action))
		}
		w := []pending{{state: t.State, action: int(t.Action[0]), reward: t.Reward}}
		if err := buffer.append(returnTransition(w, cfg.Gamma, t.NextState, t.Done)); err != nil {
			return fmt.Errorf("dqn: relabelled transition: %w", err)
		}
	}
	return nil
}

// storeStep adds a step to the n-step window and stores every return that is
// complete. With NSteps one, every step is stored at once, as in one-step
// learning. A terminal step ends all windows: the remaining steps are stored
// with no next value. A truncated episode drops its incomplete windows, since
// their next state is not an n-step successor.
func storeStep(buffer *replay, window []pending, cfg Config, obs []float64, a int, st env.Step, gammaN float64) ([]pending, error) {
	state := obs
	if cfg.NSteps > 1 {
		state = slices.Clone(obs)
	}
	window = append(window, pending{state: state, action: a, reward: st.Reward})
	if len(window) == cfg.NSteps {
		if err := buffer.append(returnTransition(window, cfg.Gamma, st.Observation, st.Terminated)); err != nil {
			return window, fmt.Errorf("dqn: transition: %w", err)
		}
		window = window[1:]
	}
	if st.Terminated {
		for len(window) > 0 {
			if err := buffer.append(returnTransition(window, cfg.Gamma, st.Observation, true)); err != nil {
				return window, fmt.Errorf("dqn: transition: %w", err)
			}
			window = window[1:]
		}
	}
	if st.Done() && !st.Terminated {
		window = window[:0]
	}
	return window, nil
}

// returnTransition is the transition from the first step of the window: its
// reward is the discounted sum of the rewards of the window.
func returnTransition(window []pending, gamma float64, next []float64, done bool) transition.Transition {
	var ret float64
	g := 1.0
	for _, p := range window {
		ret += g * p.reward
		g *= gamma
	}
	return transition.Transition{
		State:       window[0].state,
		Action:      []float64{float64(window[0].action)},
		Reward:      ret,
		NextState:   next,
		Done:        done,
		Probability: 1,
	}
}

// checkScore returns the mean return of the greedy policy of q on the check
// episodes. The check seed is fixed, so every check starts from the same states.
func checkScore(ctx context.Context, q learner, cfg Config) (float64, error) {
	policy := func(obs []float64) []float64 {
		var m []bool
		if cfg.ActionMask != nil {
			m = cfg.ActionMask(obs)
		}
		a, err := q.greedy(obs, m)
		if err != nil {
			return []float64{0}
		}
		return []float64{float64(a)}
	}
	sum, err := eval.Run(ctx, cfg.CheckEnv(), policy, eval.Config{Episodes: cfg.CheckEpisodes, Seed: 5001})
	if err != nil {
		return 0, fmt.Errorf("dqn: check: %w", err)
	}
	return sum.MeanReturn, nil
}

// priorityBeta returns the importance-weight exponent after the given number
// of steps: PriorityBeta at the start, 1 at TotalSteps.
func (c Config) priorityBeta(steps int) float64 {
	if !c.Prioritized {
		return 1
	}
	frac := math.Min(1, float64(steps)/float64(c.TotalSteps))
	return c.PriorityBeta + frac*(1-c.PriorityBeta)
}

// epsilon returns the exploration rate after the given number of steps.
func (c Config) epsilon(steps int) float64 {
	frac := math.Min(1, float64(steps)/float64(c.EpsilonSteps))
	return c.EpsilonStart + frac*(c.EpsilonEnd-c.EpsilonStart)
}

// variant reports whether the run uses a trunk with a head, which Dueling,
// Quantiles, Atoms and Noisy need.
func (c Config) variant() bool {
	return c.Dueling || c.Quantiles > 1 || c.Atoms > 1 || c.Noisy
}

// Greedy returns the policy that plays the action with the highest Q-value, of
// Result.Q or of Result.Categorical.
func Greedy(q Values) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		qs, err := q.Predict(obs)
		if err != nil {
			return []float64{0}
		}
		return []float64{float64(argmax(qs))}
	}
}

// withDefaults fills in the defaults and checks the values.
func (c Config) withDefaults() (Config, error) {
	if c.CheckpointEvery < 0 {
		return c, errors.New("dqn: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if c.CheckpointEvery > 0 && c.OnCheckpoint == nil && c.OnBranchCheckpoint == nil {
		return c, errors.New("dqn: CheckpointEvery needs OnCheckpoint (Train) or OnBranchCheckpoint (TrainBranching), which receives the checkpoints")
	}
	if c.TotalSteps <= 0 {
		return c, errors.New("dqn: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, errors.New("dqn: Gamma must be in (0, 1], the discount factor; 0.99 is the usual choice")
	}
	if c.NSteps == 0 {
		c.NSteps = 1
	}
	if c.NSteps < 1 {
		return c, errors.New("dqn: NSteps must be at least 1; 1 is the plain one-step target")
	}
	if c.Relabel != nil && c.NSteps != 1 {
		return c, fmt.Errorf("dqn: Relabel needs NSteps 1, got %d; relabelled transitions are single steps and have no n-step returns", c.NSteps)
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return c, errors.New("dqn: LearningRate must be positive and finite; set it explicitly, the value depends on the task")
	}
	if c.BufferSize == 0 {
		c.BufferSize = 50_000
	}
	if c.BatchSize == 0 {
		c.BatchSize = 64
	}
	if c.BufferSize < c.BatchSize || c.BatchSize < 1 {
		return c, errors.New("dqn: BufferSize must be at least BatchSize, and BatchSize positive; raise BufferSize or lower BatchSize")
	}
	if c.Prioritized {
		if c.PriorityAlpha == 0 {
			c.PriorityAlpha = 0.6
		}
		if c.PriorityBeta == 0 {
			c.PriorityBeta = 0.4
		}
		if !(c.PriorityAlpha > 0 && c.PriorityAlpha <= 1) || !(c.PriorityBeta >= 0 && c.PriorityBeta <= 1) {
			return c, errors.New("dqn: PriorityAlpha must be in (0, 1] and PriorityBeta in [0, 1]")
		}
	}
	if c.Quantiles < 0 {
		return c, errors.New("dqn: Quantiles must not be negative")
	}
	if c.Atoms < 0 || c.Atoms == 1 {
		return c, errors.New("dqn: Atoms must be zero (no categorical distribution) or at least 2; 51 is the usual choice")
	}
	if c.Atoms > 1 {
		if c.Quantiles > 1 {
			return c, errors.New("dqn: Atoms and Quantiles are two forms of the return distribution; set one of them")
		}
		if !(c.VMin < c.VMax) || math.IsInf(c.VMin, 0) || math.IsInf(c.VMax, 0) {
			return c, errors.New("dqn: Atoms needs VMin < VMax, both finite: the smallest and largest discounted return of the task")
		}
	}
	if c.Noisy {
		if c.NoisySigma == 0 {
			c.NoisySigma = 0.5
		}
		if !(c.NoisySigma > 0) || math.IsInf(c.NoisySigma, 0) {
			return c, errors.New("dqn: NoisySigma must be positive and finite")
		}
	}
	if c.variant() && len(c.Hidden) == 0 {
		return c, errors.New("dqn: the dueling, distributional (Quantiles, Atoms) and noisy variants need at least one hidden layer; set Hidden to a size such as {64}")
	}
	if c.KeepBest {
		if c.CheckEnv == nil {
			return c, errors.New("dqn: KeepBest needs CheckEnv, the environment the checks run on; without it the last policy is kept")
		}
		if c.CheckEvery == 0 {
			c.CheckEvery = 5000
		}
		if c.CheckEpisodes == 0 {
			c.CheckEpisodes = 10
		}
		if c.CheckEvery < 1 || c.CheckEpisodes < 1 {
			return c, errors.New("dqn: CheckEvery and CheckEpisodes must be positive")
		}
	}
	if c.Warmup == 0 {
		c.Warmup = 1000
	}
	if c.TargetEvery == 0 {
		c.TargetEvery = 500
	}
	if c.Tau < 0 || c.Tau > 1 {
		return c, errors.New("dqn: Tau must be in [0, 1]")
	}
	if c.Huber < 0 {
		c.Huber = 0
	}
	if c.EpsilonStart == 0 {
		c.EpsilonStart = 1
	}
	if c.EpsilonEnd == 0 {
		c.EpsilonEnd = 0.05
	}
	if c.EpsilonSteps == 0 {
		c.EpsilonSteps = 10_000
	}
	if c.EpsilonStart < 0 || c.EpsilonStart > 1 || c.EpsilonEnd < 0 || c.EpsilonEnd > 1 {
		return c, errors.New("dqn: exploration rates must be in [0, 1]")
	}
	if c.MaxGradNorm == 0 {
		c.MaxGradNorm = 10
	}
	return c, nil
}
