package recurrent

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/space"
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

// DQNConfig configures the recurrent DQN. The zero value is not usable:
// TotalSteps is required. Other zero fields take the defaults.
type DQNConfig struct {
	// TotalSteps is the number of environment steps to train for; required.
	TotalSteps int
	// Cell selects the recurrent layer: "gru" (default) or "lstm".
	Cell string
	// Hidden is the size of the recurrent state. Default 32.
	Hidden int
	// SeqLen is the length of a replayed window; BurnIn is the number of steps
	// before the window that are run to warm up the recurrent state without a
	// loss. Defaults 40 and 20. A window starts at a uniform position of its
	// episode, at 0 for an episode no longer than SeqLen, and its state starts
	// at zero BurnIn steps earlier (or at the episode's start). The gradient
	// flows back through the burn-in steps too.
	SeqLen, BurnIn int
	// StoredState keeps the recurrent state of every step while acting, and
	// starts the burn-in of a replayed window from the state stored at its first
	// step instead of from zero (R2D2, Kapturowski et al., 2019). The stored state
	// comes from the network at the time of acting, which has changed since; the
	// burn-in moves it towards the state of the current network. No gradient
	// flows into it. Both the online and the target network start from it.
	//
	// Experimental: at delay 100 the cue stays at chance with and without it
	// (docs/temporal.md).
	StoredState bool
	// BatchSize is the number of windows per update. Default 16.
	BatchSize int
	// BufferEpisodes bounds the episodes kept for replay. Default 2,000.
	BufferEpisodes int
	// UpdatesPerEpisode is the number of updates after each episode once
	// Warmup steps have been taken. Default 1; Warmup default 1,000.
	UpdatesPerEpisode int
	Warmup            int
	// TargetEvery is the number of updates between copies of the online
	// network to the target network. Default 100.
	TargetEvery int
	// Gamma is the discount. Default 0.99.
	Gamma float64
	// LearningRate is the Adam step size. Default 1e-3.
	LearningRate float64
	// MaxGradNorm clips the gradient's norm. Default 10.
	MaxGradNorm float64
	// EpsilonStart, EpsilonEnd and EpsilonSteps set the exploration: the rate
	// falls linearly from the start to the end over EpsilonSteps steps.
	// Defaults 1, 0.05 and half of TotalSteps.
	EpsilonStart, EpsilonEnd float64
	EpsilonSteps             int
	// NoRescale turns off the value rescaling h(x) = sign(x)(√(|x|+1) − 1) +
	// 0.001x, which keeps the targets of large returns in a small range; the
	// network learns h of the value, and the target is h(r + γ·h⁻¹(Q')).
	NoRescale bool
	// Seed drives the initialization, the exploration and the replay.
	Seed uint64
	// Progress, when not nil, is called after every finished training
	// episode. It runs on the training goroutine; a slow callback slows the
	// run.
	Progress func(Episode)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// episodes, once their updates are done, and passes it to OnCheckpoint.
	// ResumeDQN continues the run from it.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*DQNCheckpoint) error
}

func (c DQNConfig) withDefaults() (DQNConfig, error) {
	if c.TotalSteps <= 0 {
		return c, errors.New("recurrent: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Cell == "" {
		c.Cell = "gru"
	}
	if c.Cell != "gru" && c.Cell != "lstm" {
		return c, fmt.Errorf("recurrent: unknown cell %q, want gru or lstm", c.Cell)
	}
	def := func(v *int, d int) {
		if *v == 0 {
			*v = d
		}
	}
	deff := func(v *float64, d float64) {
		if *v == 0 {
			*v = d
		}
	}
	def(&c.Hidden, 32)
	def(&c.SeqLen, 40)
	def(&c.BurnIn, 20)
	def(&c.BatchSize, 16)
	def(&c.BufferEpisodes, 2000)
	def(&c.UpdatesPerEpisode, 1)
	def(&c.Warmup, 1000)
	def(&c.TargetEvery, 100)
	def(&c.EpsilonSteps, max(1, c.TotalSteps/2))
	deff(&c.Gamma, 0.99)
	deff(&c.LearningRate, 1e-3)
	deff(&c.MaxGradNorm, 10)
	deff(&c.EpsilonStart, 1)
	deff(&c.EpsilonEnd, 0.05)
	if err := checkDQNCheckpoints(c.CheckpointEvery, c.OnCheckpoint); err != nil {
		return c, err
	}
	switch {
	case c.Hidden < 1 || c.SeqLen < 1 || c.BurnIn < 0 || c.BatchSize < 1 || c.BufferEpisodes < 1 || c.UpdatesPerEpisode < 1 || c.Warmup < 0 || c.TargetEvery < 1 || c.EpsilonSteps < 1:
		return c, errors.New("recurrent: Hidden, SeqLen, BatchSize, BufferEpisodes, UpdatesPerEpisode, TargetEvery and EpsilonSteps must be positive, BurnIn and Warmup not negative; 0 takes the defaults")
	case !(c.Gamma > 0 && c.Gamma <= 1):
		return c, fmt.Errorf("recurrent: Gamma %v outside (0, 1]", c.Gamma)
	case !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0):
		return c, fmt.Errorf("recurrent: LearningRate %v must be positive and finite", c.LearningRate)
	case !(c.EpsilonStart >= 0 && c.EpsilonStart <= 1 && c.EpsilonEnd >= 0 && c.EpsilonEnd <= 1):
		return c, errors.New("recurrent: EpsilonStart and EpsilonEnd must be in [0, 1]")
	}
	return c, nil
}

// DQNResult holds the trained Q-network.
type DQNResult struct {
	// Net is the Q-network: its outputs are the (rescaled) action values.
	// Policy plays the action with the highest.
	Net Policy
	// Steps is the number of environment steps taken; Updates the number of
	// updates.
	Steps, Updates int
	// Returns holds the return of every episode, in order.
	Returns []float64
	// Loss is the mean squared error of the last update.
	Loss float64
}

// storedEpisode is one stored episode: obs has one observation more than actions,
// the last one after the final step; terminal reports that the episode ended
// in a terminal state, so its last step does not bootstrap.
type storedEpisode struct {
	obs      [][]float64
	actions  []int
	rewards  []float64
	terminal bool
	// states holds, with StoredState, the recurrent state before each step: one
	// per action, the first the zero state.
	states []State
}

const rescaleEps = 1e-3

// rescale is h(x) = sign(x)(√(|x|+1) − 1) + εx.
func rescale(x float64) float64 {
	return math.Copysign(math.Sqrt(math.Abs(x)+1)-1, x) + rescaleEps*x
}

// unrescale is the inverse of rescale.
func unrescale(x float64) float64 {
	a := (math.Sqrt(1+4*rescaleEps*(math.Abs(x)+1+rescaleEps)) - 1) / (2 * rescaleEps)
	return math.Copysign(a*a-1, x)
}

// TrainDQN trains a recurrent Q-network for a discrete action space with
// sequence replay: whole episodes are stored, and each update replays a batch
// of fixed-length windows from them, warms the recurrent state up over the
// burn-in steps, and fits double-Q targets from a target network. It is the
// value-based counterpart of Train for decisions that depend on the past.
func TrainDQN(ctx context.Context, e env.Env, cfg DQNConfig) (*DQNResult, error) {
	return trainDQN(ctx, e, cfg, nil)
}

// ResumeDQN continues the run of the checkpoint with the same configuration and
// an environment of the same kind, and gives the same result as a run that was
// never interrupted.
func ResumeDQN(ctx context.Context, e env.Env, cfg DQNConfig, from *DQNCheckpoint) (*DQNResult, error) {
	if from == nil {
		return nil, errors.New("recurrent: ResumeDQN needs a checkpoint; use TrainDQN to start a run")
	}
	return trainDQN(ctx, e, cfg, from)
}

func trainDQN(ctx context.Context, e env.Env, cfg DQNConfig, from *DQNCheckpoint) (*DQNResult, error) {
	if e == nil {
		return nil, errors.New("recurrent: TrainDQN needs an environment; pass the environment to learn in")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	d, ok := e.ActionSpace().(space.Discrete)
	if !ok {
		return nil, errors.New("recurrent: TrainDQN needs a discrete action space")
	}
	src := rand.NewPCG(cfg.Seed, 23)
	rng := rand.New(src)
	obs, err := e.Reset(rng)
	if err != nil {
		return nil, fmt.Errorf("recurrent: reset: %w", err)
	}
	online, err := newCell(cfg.Cell, len(obs), cfg.Hidden, d.N(), rng)
	if err != nil {
		return nil, err
	}
	target := online.newGrads()
	copyParams(target, online)
	opt := newAdam(online, cfg.LearningRate)
	res := &DQNResult{Net: online.(Policy)}
	var buffer []storedEpisode
	run := dqnRun{cell: cfg.Cell, online: online, target: target, opt: opt, buffer: &buffer, src: src, res: res}
	if from != nil {
		if err := run.restore(from, cfg, d.N()); err != nil {
			return nil, err
		}
	}
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		if res.Steps > 0 {
			if obs, err = e.Reset(rng); err != nil {
				return res, fmt.Errorf("recurrent: reset: %w", err)
			}
		}
		ep := storedEpisode{obs: [][]float64{append([]float64(nil), obs...)}}
		s := online.newState()
		ret := 0.0
		for {
			if cfg.StoredState {
				ep.states = append(ep.states, append(State(nil), s...))
			}
			y, next, err := online.step(s, obs)
			if err != nil {
				return res, err
			}
			s = next
			frac := math.Min(1, float64(res.Steps)/float64(cfg.EpsilonSteps))
			eps := cfg.EpsilonStart + frac*(cfg.EpsilonEnd-cfg.EpsilonStart)
			a := argmax(y)
			if rng.Float64() < eps {
				a = rng.IntN(d.N())
			}
			st, err := e.Step([]float64{float64(a)})
			if err != nil {
				return res, fmt.Errorf("recurrent: step: %w", err)
			}
			res.Steps++
			ret += st.Reward
			obs = st.Observation
			ep.actions = append(ep.actions, a)
			ep.rewards = append(ep.rewards, st.Reward)
			ep.obs = append(ep.obs, append([]float64(nil), obs...))
			if st.Done() {
				ep.terminal = st.Terminated
				break
			}
		}
		res.Returns = append(res.Returns, ret)
		if cfg.Progress != nil {
			cfg.Progress(Episode{Index: len(res.Returns), Steps: res.Steps, Return: ret})
		}
		buffer = append(buffer, ep)
		if len(buffer) > cfg.BufferEpisodes {
			buffer = buffer[1:]
		}
		if res.Steps >= cfg.Warmup {
			if err := dqnUpdates(buffer, online, target, opt, cfg, rng, res); err != nil {
				return res, err
			}
		}
		if cfg.CheckpointEvery > 0 && len(res.Returns)%cfg.CheckpointEvery == 0 {
			if err := cfg.OnCheckpoint(run.checkpoint()); err != nil {
				return res, err
			}
		}
	}
	return res, nil
}

// dqnUpdates makes the updates that follow an episode.
func dqnUpdates(buffer []storedEpisode, online, target cell, opt *adam, cfg DQNConfig, rng *rand.Rand, res *DQNResult) error {
	for range cfg.UpdatesPerEpisode {
		loss, err := dqnUpdate(buffer, online, target, opt, cfg, rng)
		if err != nil {
			return err
		}
		res.Loss = loss
		res.Updates++
		if res.Updates%cfg.TargetEvery == 0 {
			copyParams(target, online)
		}
	}
	return nil
}

// copyParams copies the parameters of src into dst, cells of the same shape.
func copyParams(dst, src cell) {
	d := dst.tensors()
	for i, t := range src.tensors() {
		copy(*d[i], *t)
	}
}

// dqnUpdate makes one gradient step on a batch of windows and returns its
// mean squared error.
func dqnUpdate(buffer []storedEpisode, online, target cell, opt *adam, cfg DQNConfig, rng *rand.Rand) (float64, error) {
	grads := online.newGrads()
	loss, count := 0.0, 0
	type window struct {
		ep         *storedEpisode
		from, s, e int // run from from, learn on [s, e)
	}
	ws := make([]window, cfg.BatchSize)
	for i := range ws {
		ep := &buffer[rng.IntN(len(buffer))]
		T := len(ep.actions)
		s := 0
		if T > cfg.SeqLen {
			s = rng.IntN(T - cfg.SeqLen + 1)
		}
		ws[i] = window{ep: ep, from: max(0, s-cfg.BurnIn), s: s, e: min(T, s+cfg.SeqLen)}
		count += ws[i].e - ws[i].s
	}
	for _, w := range ws {
		xs := w.ep.obs[w.from : w.e+1]
		var start State // zero, or the stored state of the window's first step
		if cfg.StoredState {
			start = w.ep.states[w.from]
		}
		ot, err := online.forwardFrom(start, xs)
		if err != nil {
			return 0, err
		}
		tt, err := target.forwardFrom(start, xs)
		if err != nil {
			return 0, err
		}
		dOut := make([][]float64, len(xs))
		for k := range dOut {
			dOut[k] = make([]float64, len(ot.Output[k]))
		}
		for t := w.s; t < w.e; t++ {
			k := t - w.from
			r := w.ep.rewards[t]
			y := r
			if !w.ep.terminal || t != len(w.ep.actions)-1 {
				next := tt.Output[k+1][argmax(ot.Output[k+1])]
				if !cfg.NoRescale {
					next = unrescale(next)
				}
				y = r + cfg.Gamma*next
			}
			if !cfg.NoRescale {
				y = rescale(y)
			}
			a := w.ep.actions[t]
			diff := ot.Output[k][a] - y
			loss += diff * diff
			dOut[k][a] = diff / float64(count)
		}
		if err := ot.Backward(dOut, grads); err != nil {
			return 0, err
		}
	}
	opt.step(grads, cfg.MaxGradNorm)
	return loss / float64(count), nil
}
