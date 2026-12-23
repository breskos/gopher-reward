// Package dqn trains a value network for discrete actions with deep Q-learning:
// a replay buffer of past transitions, a target network that changes slowly,
// and optionally the double estimate of the target.
//
// The network maps an observation to one Q-value per action. Its update is the
// gradient of the (Huber) loss on the Q-value of the action that was taken,
// given to gopher-learn as nn.Network.TrainBatchGradient. The replay buffer is
// a transition.Log, so the transitions are the same ones the evaluation and the
// off-policy estimators read.
//
// A run is a pure function of its seed.
package dqn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Config configures a run. TotalSteps is required; every other zero field takes
// the default given below.
type Config struct {
	// TotalSteps is the number of environment steps; required.
	TotalSteps int
	// Hidden holds the neurons of each hidden layer. Default {64, 64}.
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
	// this many updates. Default 500. Ignored when TargetTau is set.
	TargetEvery int
	// TargetTau, when set, moves the target network a share TargetTau towards
	// the online network after every update instead of copying it. Typical
	// values are 0.005 to 0.01.
	TargetTau float64
	// Double selects the double estimate of the target (Double DQN).
	Double bool
	// Huber is the threshold of the Huber loss on the TD error. Zero and negative
	// values use the squared error, the default: on cart-pole it learned better
	// than every threshold tried (see docs/dqn.md).
	Huber float64
	// EpsilonStart and EpsilonEnd bound the exploration rate, which decays
	// linearly over EpsilonSteps. Defaults 1, 0.05 and 10,000 steps.
	EpsilonStart, EpsilonEnd float64
	EpsilonSteps             int
	// MaxGradNorm clips the overall gradient norm of each update. Default 10.
	MaxGradNorm float64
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
	// Seed drives the environment, the exploration, the initialization and the
	// sampling of the replay buffer.
	Seed uint64
}

// Result is the outcome of a run.
type Result struct {
	// Q maps an observation to the Q-value of every action.
	Q *nn.Network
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
}

// Train learns Q on e and returns the network. The environment must have a
// discrete action space. ctx is checked before every step.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	d, ok := e.ActionSpace().(space.Discrete)
	if !ok {
		return nil, errors.New("dqn: the action space must be discrete")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, err
	}

	envRng := rand.New(rand.NewPCG(cfg.Seed, 11))
	netRng := rand.New(rand.NewPCG(cfg.Seed, 22))
	exploreRng := rand.New(rand.NewPCG(cfg.Seed, 33))
	batchRng := rand.New(rand.NewPCG(cfg.Seed, 44))

	obs, err := e.Reset(envRng)
	if err != nil {
		return nil, fmt.Errorf("dqn: reset: %w", err)
	}
	q, err := nn.New(nn.Config{
		Inputs:           len(obs),
		Hidden:           cfg.Hidden,
		Outputs:          d.N(),
		HiddenActivation: nn.ReLU,
		OutputActivation: nn.Linear,
		Rand:             netRng,
	})
	if err != nil {
		return nil, fmt.Errorf("dqn: network: %w", err)
	}
	target := q.Clone()
	buffer, err := newReplay(cfg.BufferSize, cfg.Prioritized, cfg.PriorityAlpha)
	if err != nil {
		return nil, err
	}
	step := nn.Step{
		Optimizer:    nn.DefaultAdam(),
		LearningRate: cfg.LearningRate,
		ClipNorm:     cfg.MaxGradNorm,
		Rand:         netRng,
	}

	res := &Result{Q: q}
	var best *nn.Network
	bestScore := math.Inf(-1)
	episodeReturn := 0.0
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		eps := cfg.epsilon(res.Steps)
		var a int
		if exploreRng.Float64() < eps {
			a = exploreRng.IntN(d.N())
		} else {
			qs, err := q.Predict(obs)
			if err != nil {
				return res, err
			}
			a = argmax(qs)
		}

		st, err := e.Step([]float64{float64(a)})
		if err != nil {
			return res, fmt.Errorf("dqn: step: %w", err)
		}
		res.Steps++
		episodeReturn += st.Reward
		// Done means termination only: a truncated episode is bootstrapped from
		// its last observation, which is stored as NextState.
		if err := buffer.append(transition.Transition{
			State:       obs,
			Action:      []float64{float64(a)},
			Reward:      st.Reward,
			NextState:   st.Observation,
			Done:        st.Terminated,
			Probability: 1,
		}); err != nil {
			return res, fmt.Errorf("dqn: transition: %w", err)
		}

		if st.Done() {
			res.Returns = append(res.Returns, episodeReturn)
			episodeReturn = 0
			obs, err = e.Reset(envRng)
			if err != nil {
				return res, fmt.Errorf("dqn: reset: %w", err)
			}
		} else {
			obs = st.Observation
		}

		if res.Steps < cfg.Warmup || buffer.Len() < cfg.BatchSize {
			continue
		}
		if err := update(q, target, buffer, cfg, step, batchRng, cfg.priorityBeta(res.Steps)); err != nil {
			return res, err
		}
		res.Updates++
		if cfg.TargetTau > 0 {
			if err := target.Blend(q, cfg.TargetTau); err != nil {
				return res, err
			}
		} else if res.Updates%cfg.TargetEvery == 0 {
			target = q.Clone()
		}
		if cfg.KeepBest && res.Steps%cfg.CheckEvery == 0 {
			score, err := checkScore(ctx, q, cfg)
			if err != nil {
				return res, err
			}
			if score > bestScore {
				bestScore, best = score, q.Clone()
				res.BestScore, res.BestStep = score, res.Steps
			}
		}
	}
	if cfg.KeepBest {
		if best == nil {
			// No check ran: the run is shorter than CheckEvery after warm-up.
			best = q.Clone()
		}
		res.Q = best
	}
	return res, nil
}

// checkScore returns the mean return of the greedy policy of q on the check
// episodes. The check seed is fixed, so every check starts from the same states.
func checkScore(ctx context.Context, q *nn.Network, cfg Config) (float64, error) {
	sum, err := eval.Run(ctx, cfg.CheckEnv(), Greedy(q), eval.Config{Episodes: cfg.CheckEpisodes, Seed: 5001})
	if err != nil {
		return 0, fmt.Errorf("dqn: check: %w", err)
	}
	return sum.MeanReturn, nil
}

// update makes one gradient step on a batch of the replay buffer. With
// priorities, each transition's loss is weighted by its importance weight, and
// its TD error sets its new priority.
func update(q, target *nn.Network, buffer *replay, cfg Config, step nn.Step, rng *rand.Rand, beta float64) error {
	batch, slots, weights, err := buffer.sample(rng, cfg.BatchSize, beta)
	if err != nil {
		return fmt.Errorf("dqn: sample: %w", err)
	}
	n := len(batch)
	xs := make([][]float64, n)
	acts := make([]int, n)
	targets := make([]float64, n)
	for i, t := range batch {
		xs[i] = t.State
		acts[i] = int(t.Action[0])
		var qNextOnline []float64
		if cfg.Double && !t.Done {
			qNextOnline, err = q.Predict(t.NextState)
			if err != nil {
				return err
			}
		}
		var qNextTarget []float64
		if !t.Done {
			qNextTarget, err = target.Predict(t.NextState)
			if err != nil {
				return err
			}
		}
		targets[i] = Targets(t.Reward, t.Done, cfg.Gamma, qNextOnline, qNextTarget, cfg.Double)
	}

	errs := make([]float64, n)
	grad := func(k int, y, dz []float64) float64 {
		e := y[acts[k]] - targets[k]
		errs[k] = e
		g, loss := HuberGradient(e, cfg.Huber)
		// Only the Q-value of the action taken has an error; the others get no gradient.
		dz[acts[k]] = weights[k] * g
		return weights[k] * loss
	}
	if _, err := q.TrainBatchGradient(xs, grad, step); err != nil {
		return fmt.Errorf("dqn: update: %w", err)
	}
	return buffer.updatePriorities(slots, errs)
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

// Greedy returns the policy that plays the action with the highest Q-value.
func Greedy(q *nn.Network) func(obs []float64) []float64 {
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
	if c.TotalSteps <= 0 {
		return c, errors.New("dqn: TotalSteps must be positive")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, errors.New("dqn: Gamma must be in (0, 1]")
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return c, errors.New("dqn: LearningRate must be positive and finite")
	}
	if c.BufferSize == 0 {
		c.BufferSize = 50_000
	}
	if c.BatchSize == 0 {
		c.BatchSize = 64
	}
	if c.BufferSize < c.BatchSize || c.BatchSize < 1 {
		return c, errors.New("dqn: BufferSize must be at least BatchSize, and BatchSize positive")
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
	if c.KeepBest {
		if c.CheckEnv == nil {
			return c, errors.New("dqn: KeepBest needs CheckEnv")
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
	if c.TargetTau < 0 || c.TargetTau > 1 {
		return c, errors.New("dqn: TargetTau must be in [0, 1]")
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
