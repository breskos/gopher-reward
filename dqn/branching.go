package dqn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// BranchResult is the outcome of TrainBranching.
type BranchResult struct {
	// Q is the network. Its outputs are the Q-values of each branch, one block per
	// dimension of the action: block k holds Sizes[k] values, one per choice of
	// dimension k. Policy, or BranchGreedy, acts with it.
	Q *nn.Network
	// Sizes is the number of choices of each dimension.
	Sizes []int
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Updates is the number of gradient updates made.
	Updates int
	mask    func(obs []float64) []bool // Config.ActionMask, for Policy
}

// TrainBranching learns a Q-function for a multi-discrete action space, the
// branching form of DQN. The network has one block of outputs per dimension; the
// value of an action is the sum of the values of its choices, and the target sums
// the best value of each block of the next state. Every dimension is chosen by its
// own block, so the number of outputs grows with the sum of the sizes, not with
// their product.
//
// ActionMask (v0.39) has one entry per choice of every dimension, the dimensions
// one after the other, and every dimension needs an allowed choice: the greedy
// choice, the exploration and the best value of the next state's blocks keep to
// it. The options Dueling, Noisy, Quantiles, Double, Prioritized, NSteps, Relabel
// and KeepBest are not supported here and are refused; the other
// fields of Config have the same meaning as in Train. Checkpoints go to
// OnBranchCheckpoint; ResumeBranching continues a run from one.
func TrainBranching(ctx context.Context, e env.Env, cfg Config) (*BranchResult, error) {
	if e == nil {
		return nil, errors.New("dqn: TrainBranching needs an environment; pass the environment to learn in")
	}
	return runBranching(ctx, e, cfg, nil)
}

// ResumeBranching continues the run of from with cfg, which must describe the
// same run (the same network, buffer size and seed). With the environment's
// state in the checkpoint the episode in progress continues; without it a new
// episode starts.
func ResumeBranching(ctx context.Context, e env.Env, cfg Config, from *BranchCheckpoint) (*BranchResult, error) {
	if from == nil {
		return nil, errors.New("dqn: ResumeBranching needs a checkpoint; use TrainBranching to start a run")
	}
	return runBranching(ctx, e, cfg, from)
}

func runBranching(ctx context.Context, e env.Env, cfg Config, from *BranchCheckpoint) (*BranchResult, error) {
	ms, ok := e.ActionSpace().(space.MultiDiscrete)
	if !ok {
		return nil, fmt.Errorf("dqn: TrainBranching needs a multi-discrete action space, got %T; use Train for one discrete action", e.ActionSpace())
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if err := cfg.branchingCheck(); err != nil {
		return nil, err
	}
	sizes := ms.Sizes()
	offsets := make([]int, len(sizes))
	total := 0
	for k, n := range sizes {
		offsets[k] = total
		total += n
	}

	s := branchState{
		envSrc: rand.NewPCG(cfg.Seed, 11), netSrc: rand.NewPCG(cfg.Seed, 22),
		exploreSrc: rand.NewPCG(cfg.Seed, 33), batchSrc: rand.NewPCG(cfg.Seed, 44),
		e: e, sizes: sizes,
	}
	envRng := rand.New(s.envSrc)
	netRng := rand.New(s.netSrc)
	exploreRng := rand.New(s.exploreSrc)
	batchRng := rand.New(s.batchSrc)
	lastCP := -1
	if from == nil {
		s.obs, err = e.Reset(envRng)
		if err != nil {
			return nil, fmt.Errorf("dqn: reset: %w", err)
		}
		s.q, err = nn.New(nn.Config{
			Inputs: len(s.obs), Hidden: cfg.Hidden, Outputs: total,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
		})
		if err != nil {
			return nil, fmt.Errorf("dqn: network: %w", err)
		}
		s.target = s.q.Clone()
		s.buffer, err = transition.NewLog(cfg.BufferSize)
		must.OK(err) // the buffer size was checked by the defaults
		s.step = nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
		s.res = &BranchResult{Q: s.q, Sizes: sizes}
	} else {
		if err := from.restore(&s, cfg, netRng); err != nil {
			return nil, err
		}
		lastCP = s.res.Steps
		if s.obs == nil { // no environment snapshot: the episode in progress starts again
			s.obs, err = e.Reset(envRng)
			if err != nil {
				return nil, fmt.Errorf("dqn: reset: %w", err)
			}
			s.episode = 0
		}
	}
	q, target, buffer, step, res := s.q, s.target, s.buffer, s.step, s.res
	res.mask = cfg.ActionMask
	pred := infer.NewCache()
	var batchBuf []transition.Transition

	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		if cfg.CheckpointEvery > 0 && res.Steps > 0 && res.Steps != lastCP && res.Steps%cfg.CheckpointEvery == 0 {
			s.q, s.target, s.step, s.res = q, target, step, res
			cp, err := s.checkpoint()
			if err != nil {
				return res, err
			}
			if err := cfg.OnBranchCheckpoint(cp); err != nil {
				return res, fmt.Errorf("dqn: checkpoint: %w", err)
			}
			lastCP = res.Steps
		}
		action := make([]float64, len(sizes))
		var m []bool
		if cfg.ActionMask != nil {
			m = cfg.ActionMask(s.obs)
			if err := mask.CheckBlocks(m, sizes); err != nil {
				return res, fmt.Errorf("dqn: %w", err)
			}
		}
		if exploreRng.Float64() < cfg.epsilon(res.Steps) {
			for k, n := range sizes {
				if m == nil {
					action[k] = float64(exploreRng.IntN(n))
				} else {
					action[k] = float64(mask.Random(exploreRng, m[offsets[k]:offsets[k]+n], n))
				}
			}
		} else {
			y, err := pred.Predict(q, s.obs)
			if err != nil {
				return res, fmt.Errorf("dqn: act: %w", err)
			}
			for k := range sizes {
				action[k] = float64(blockGreedy(y, m, offsets[k], sizes[k]))
			}
		}
		st, err := e.Step(action)
		if err != nil {
			return res, fmt.Errorf("dqn: step: %w", err)
		}
		res.Steps++
		s.episode += st.Reward
		tr := transition.Transition{
			State: s.obs, Action: action, Reward: st.Reward,
			NextState: st.Observation, Done: st.Terminated, Probability: 1,
		}
		if err := buffer.Append(tr); err != nil {
			return res, fmt.Errorf("dqn: transition: %w", err)
		}
		if st.Done() {
			res.Returns = append(res.Returns, s.episode)
			if cfg.Progress != nil {
				cfg.Progress(Episode{Index: len(res.Returns), Steps: res.Steps, Return: s.episode})
			}
			s.episode = 0
			s.obs, err = e.Reset(envRng)
			if err != nil {
				return res, fmt.Errorf("dqn: reset: %w", err)
			}
		} else {
			s.obs = st.Observation
		}

		if res.Steps < cfg.Warmup || buffer.Len() < cfg.BatchSize {
			continue
		}
		batch, err := buffer.SampleInto(batchRng, batchBuf, cfg.BatchSize)
		if err != nil {
			return res, fmt.Errorf("dqn: sample: %w", err)
		}
		batchBuf = batch
		if err := branchUpdate(batch, q, target, step, offsets, sizes, cfg, pred); err != nil {
			return res, err
		}
		res.Updates++
		if cfg.Tau > 0 {
			if err := target.Blend(q, cfg.Tau); err != nil {
				return res, err
			}
		} else if res.Steps%cfg.TargetEvery == 0 {
			target = q.Clone()
		}
	}
	return res, nil
}

// branchUpdate makes one gradient step on the batch. The target of a transition
// is its reward plus the discounted sum, over the blocks, of the best value of
// each block in the next state (the target network's). The loss is the squared
// (or Huber) error of the sum of the chosen values against the target; each
// chosen value receives the same error signal.
func branchUpdate(batch []transition.Transition, q, target *nn.Network, step nn.Step,
	offsets, sizes []int, cfg Config, pred *infer.Cache) error {
	n := len(batch)
	ys := make([]float64, n)
	xs := make([][]float64, n)
	acts := make([][]int, n)
	for i, t := range batch {
		ys[i] = t.Reward
		if !t.Done {
			qn, err := pred.Predict(target, t.NextState)
			must.OK(err) // the next state has the network's input size
			var m []bool
			if cfg.ActionMask != nil {
				if m = cfg.ActionMask(t.NextState); mask.CheckBlocks(m, sizes) != nil {
					return fmt.Errorf("dqn: update: %w", mask.CheckBlocks(m, sizes))
				}
			}
			for k := range sizes {
				ys[i] += cfg.Gamma * qn[offsets[k]+blockGreedy(qn, m, offsets[k], sizes[k])]
			}
		}
		xs[i] = t.State
		acts[i] = make([]int, len(sizes))
		for k := range sizes {
			acts[i][k] = int(t.Action[k])
		}
	}
	grad := func(i int, y, dz []float64) float64 {
		sum := 0.0
		for k := range sizes {
			sum += y[offsets[k]+acts[i][k]]
		}
		err := sum - ys[i]
		g := err
		if cfg.Huber > 0 {
			g = math.Max(-cfg.Huber, math.Min(cfg.Huber, err))
		}
		for k := range sizes {
			dz[offsets[k]+acts[i][k]] = g
		}
		return 0.5 * err * err
	}
	if _, err := q.TrainBatchGradient(xs, grad, step); err != nil {
		return fmt.Errorf("dqn: update: %w", err)
	}
	return nil
}

// branchingCheck refuses the options that TrainBranching does not support.
func (c Config) branchingCheck() error {
	switch {
	case c.Dueling || c.Noisy || c.Quantiles > 1 || c.Atoms > 1:
		return errors.New("dqn: TrainBranching does not support Dueling, Noisy, Quantiles or Atoms yet")
	case c.Double:
		return errors.New("dqn: TrainBranching does not support Double yet")
	case c.Prioritized:
		return errors.New("dqn: TrainBranching does not support Prioritized replay yet")
	case c.NSteps > 1:
		return errors.New("dqn: TrainBranching does not support NSteps yet; use one step")
	case c.Relabel != nil:
		return errors.New("dqn: TrainBranching does not support Relabel yet")
	case c.KeepBest:
		return errors.New("dqn: TrainBranching does not support KeepBest yet")
	case c.CheckpointEvery > 0 && c.OnBranchCheckpoint == nil:
		return errors.New("dqn: TrainBranching needs OnBranchCheckpoint when CheckpointEvery is positive; OnCheckpoint is for Train")
	}
	return nil
}

// blockGreedy returns the best allowed choice of the block of y at off with n
// choices; a nil mask allows every choice.
func blockGreedy(y []float64, m []bool, off, n int) int {
	if m == nil {
		return argmax(y[off : off+n])
	}
	return mask.Greedy(y[off:off+n], m[off:off+n])
}

// MaskedBranchGreedy is BranchGreedy restricted, in every dimension, to the
// allowed choices of the mask, laid out as Config.ActionMask describes for
// TrainBranching. A mask that does not fit gives the first choice of every
// dimension.
func MaskedBranchGreedy(q *nn.Network, sizes []int, allowed func(obs []float64) []bool) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		out := make([]float64, len(sizes))
		y, err := q.Predict(obs)
		if err != nil {
			return out
		}
		m := allowed(obs)
		if mask.CheckBlocks(m, sizes) != nil || len(m) != len(y) {
			return out
		}
		off := 0
		for k, n := range sizes {
			out[k] = float64(blockGreedy(y, m, off, n))
			off += n
		}
		return out
	}
}

// BranchGreedy returns the policy that chooses, for every dimension, the choice
// with the highest value in its block of the network.
func BranchGreedy(q *nn.Network, sizes []int) func(obs []float64) []float64 {
	return func(obs []float64) []float64 {
		y, err := q.Predict(obs)
		out := make([]float64, len(sizes))
		if err != nil {
			return out
		}
		off := 0
		for k, n := range sizes {
			out[k] = float64(argmax(y[off : off+n]))
			off += n
		}
		return out
	}
}
