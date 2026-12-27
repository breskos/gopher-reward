// Package rnd adds an exploration bonus by random network distillation (Burda
// et al. 2019): a predictor network learns to reproduce the output of a fixed,
// randomly initialized target network on the observations the agent sees. On
// observations seen often the prediction error is small; on new ones it is
// large, so the error is a bonus for novelty that works for any observation
// space and needs no counts.
//
// [Wrap] turns an environment into one whose reward is the extrinsic reward
// plus Coef times the bonus of the next observation, and trains the predictor
// on the observations as they come. Any learner can use the wrapped
// environment. Evaluate the trained policy on the unwrapped environment.
//
// The observations are normalized with running statistics ([env.ObsStats]) and
// clipped before they enter the networks; the bonus is divided by the running
// standard deviation of the bonuses, so Coef does not depend on the scale of
// the error. The paper keeps the intrinsic return apart from the extrinsic one
// with a second value head and treats it as non-episodic; here the bonus is
// added to the reward, a simplification that keeps every learner unchanged.
//
// Experimental: the gate on the sparse grid is met only at the margin
// (docs/gates.md).
package rnd

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Config configures the bonus. Zero fields take the defaults given below.
type Config struct {
	// Hidden holds the hidden layers of the predictor and of the target, ReLU.
	// Default {64, 64}.
	Hidden []int
	// Features is the size of the output of both networks. Default 32.
	Features int
	// LearningRate is the Adam step size of the predictor. Default 1e-3.
	LearningRate float64
	// Coef multiplies the normalized bonus before it is added to the reward.
	// Zero takes 1; a negative value is rejected.
	Coef float64
	// UpdateEvery is the number of steps between two updates of the predictor;
	// each update makes Epochs passes over the observations since the last one.
	// Default 128 and 1.
	UpdateEvery int
	Epochs      int
	// BatchSize is the minibatch size of the predictor's updates. Default 32.
	BatchSize int
	// Clip bounds the normalized observations to [−Clip, Clip]. Default 5.
	Clip float64
	// DecaySteps lets Coef fall linearly to zero over that many observations,
	// so that the learner ends on the task's own reward. Zero keeps Coef. Set
	// it, to about half of the training steps, when reaching the goal ends the
	// episode: the bonus is positive at every step, so with a constant Coef an
	// episode that ends early loses the bonuses it would still have collected,
	// and the learner can prefer wandering to the goal.
	DecaySteps int
	// Seed drives the initialization of both networks and the minibatches.
	Seed uint64
}

func (c Config) withDefaults() (Config, error) {
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	def := func(v *int, d int) {
		if *v == 0 {
			*v = d
		}
	}
	def(&c.Features, 32)
	def(&c.UpdateEvery, 128)
	def(&c.Epochs, 1)
	def(&c.BatchSize, 32)
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if c.Coef == 0 {
		c.Coef = 1
	}
	if c.Clip == 0 {
		c.Clip = 5
	}
	switch {
	case c.Features < 1 || c.UpdateEvery < 1 || c.Epochs < 1 || c.BatchSize < 1:
		return c, errors.New("rnd: Features, UpdateEvery, Epochs and BatchSize must be positive; 0 takes the default")
	case !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0):
		return c, fmt.Errorf("rnd: LearningRate %v must be positive and finite; 1e-3 is the default", c.LearningRate)
	case !(c.Coef > 0) || math.IsInf(c.Coef, 0):
		return c, fmt.Errorf("rnd: Coef %v must be positive and finite; 1 is the default", c.Coef)
	case !(c.Clip > 0):
		return c, fmt.Errorf("rnd: Clip %v must be positive; 5 is the default", c.Clip)
	case c.DecaySteps < 0:
		return c, errors.New("rnd: DecaySteps must not be negative; 0 keeps Coef constant")
	}
	return c, nil
}

// Bonus holds the two networks, the statistics and the observations waiting
// for the next update of the predictor. It is not safe for concurrent use.
type Bonus struct {
	cfg       Config
	target    *nn.Network
	predictor *nn.Network
	step      nn.Step
	obs       *env.ObsStats
	rng       *rand.Rand
	pending   [][]float64 // normalized observations since the last update
	// The running mean and variance of the raw bonuses (Welford).
	count      float64
	mean, m2   float64
	updates    int
	lastLoss   float64
	normalized []float64 // scratch
}

// New returns a bonus for observations of size dim.
func New(dim int, cfg Config) (*Bonus, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if dim < 1 {
		return nil, fmt.Errorf("rnd: observation size %d; it must be at least 1", dim)
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, 0x52_4e_44))
	mk := func() (*nn.Network, error) {
		return nn.New(nn.Config{
			Inputs: dim, Hidden: cfg.Hidden, Outputs: cfg.Features,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rng,
		})
	}
	target, err := mk()
	if err != nil {
		return nil, fmt.Errorf("rnd: target: %w", err)
	}
	predictor, err := mk()
	must.OK(err) // the target with the same configuration was made
	stats, err := env.NewObsStats(dim)
	must.OK(err) // dim is at least 1
	return &Bonus{
		cfg: cfg, target: target, predictor: predictor, obs: stats, rng: rng,
		step:       nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: 10, Rand: rng},
		normalized: make([]float64, dim),
	}, nil
}

// normalize returns obs centred, scaled by the running statistics and clipped.
func (b *Bonus) normalize(obs []float64) []float64 {
	mean, std := b.obs.Mean(), b.obs.Std()
	out := make([]float64, len(obs))
	for i, v := range obs {
		s := std[i]
		if !(s > 1e-8) {
			s = 1
		}
		out[i] = math.Max(-b.cfg.Clip, math.Min(b.cfg.Clip, (v-mean[i])/s))
	}
	return out
}

// error returns the squared prediction error on a normalized observation,
// which has the size of the networks' input: the statistics checked it.
func (b *Bonus) error(x []float64) float64 {
	t, err := b.target.Predict(x)
	must.OK(err)
	p, err := b.predictor.Predict(x)
	must.OK(err)
	e := 0.0
	for i := range t {
		d := p[i] - t[i]
		e += d * d
	}
	return e / float64(len(t))
}

// Observe adds obs to the statistics, returns its normalized bonus and keeps it
// for the next update of the predictor, which runs every UpdateEvery calls.
func (b *Bonus) Observe(obs []float64) (float64, error) {
	if err := b.obs.Add(obs); err != nil {
		return 0, fmt.Errorf("rnd: %w", err)
	}
	x := b.normalize(obs)
	raw := b.error(x)
	b.count++
	d := raw - b.mean
	b.mean += d / b.count
	b.m2 += d * (raw - b.mean)
	b.pending = append(b.pending, x)
	if len(b.pending) >= b.cfg.UpdateEvery {
		if err := b.update(); err != nil {
			return 0, err
		}
	}
	std := 1.0
	if b.count > 1 {
		std = math.Sqrt(b.m2 / (b.count - 1))
	}
	if !(std > 1e-8) {
		std = 1
	}
	return raw / std, nil
}

// update trains the predictor on the pending observations.
func (b *Bonus) update() error {
	targets := make([][]float64, len(b.pending))
	for i, x := range b.pending {
		t, err := b.target.Predict(x)
		must.OK(err)
		targets[i] = t
	}
	order := make([]int, len(b.pending))
	for i := range order {
		order[i] = i
	}
	for range b.cfg.Epochs {
		b.rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		for start := 0; start < len(order); start += b.cfg.BatchSize {
			end := min(start+b.cfg.BatchSize, len(order))
			xs := make([][]float64, 0, end-start)
			ts := make([][]float64, 0, end-start)
			for _, i := range order[start:end] {
				xs = append(xs, b.pending[i])
				ts = append(ts, targets[i])
			}
			loss, err := b.predictor.TrainBatchWith(xs, ts, b.step)
			if err != nil {
				return fmt.Errorf("rnd: predictor: %w", err)
			}
			b.lastLoss = loss
		}
	}
	b.updates++
	b.pending = b.pending[:0]
	return nil
}

// Updates returns the number of updates of the predictor so far.
func (b *Bonus) Updates() int { return b.updates }

// Loss returns the loss of the predictor's last minibatch.
func (b *Bonus) Loss() float64 { return b.lastLoss }

// Wrap returns e with the bonus of every next observation, times Coef, added
// to the reward. The observation space must be a Box. The wrapper keeps the
// extrinsic return of the episode in progress in Extrinsic.
func Wrap(e env.Env, b *Bonus) (*Env, error) {
	if e == nil || b == nil {
		return nil, errors.New("rnd: Wrap needs an environment and a bonus from New")
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("rnd: the observation space must be a Box, got %T; encode it first", e.ObservationSpace())
	}
	if box.Dim() != b.obs.Dim() {
		return nil, fmt.Errorf("rnd: observations have %d values, the bonus was made for %d", box.Dim(), b.obs.Dim())
	}
	return &Env{Env: e, bonus: b}, nil
}

// Env is an environment with the exploration bonus added to its reward.
type Env struct {
	env.Env
	bonus *Bonus
	// Extrinsic is the return of the inner environment in the episode in
	// progress, without the bonus.
	Extrinsic float64
	// Intrinsic is the sum of the bonuses added in the episode in progress.
	Intrinsic float64
}

// Reset starts an episode of the inner environment.
func (w *Env) Reset(rng *rand.Rand) ([]float64, error) {
	w.Extrinsic, w.Intrinsic = 0, 0
	return w.Env.Reset(rng)
}

// Step steps the inner environment and adds Coef times the bonus of the next
// observation to the reward.
func (w *Env) Step(action []float64) (env.Step, error) {
	st, add, err := w.step(action)
	st.Reward += add
	return st, err
}

// step steps the inner environment, trains the predictor on the next
// observation and returns the bonus times the current Coef.
func (w *Env) step(action []float64) (env.Step, float64, error) {
	st, err := w.Env.Step(action)
	if err != nil {
		return st, 0, err
	}
	bonus, err := w.bonus.Observe(st.Observation)
	if err != nil {
		return st, 0, err
	}
	w.Extrinsic += st.Reward
	coef := w.bonus.cfg.Coef
	if n := w.bonus.cfg.DecaySteps; n > 0 {
		coef *= math.Max(0, 1-w.bonus.count/float64(n))
	}
	add := coef * bonus
	w.Intrinsic += add
	return st, add, nil
}

// WrapIntrinsic returns e with the bonus reported apart from the reward: the
// reward stays the task's own, and LastIntrinsic gives the bonus of the last
// step, times Coef (see env.IntrinsicReporter). A learner with a value head of
// its own for the bonus uses it, as pg.Config.Intrinsic does; the paper keeps
// the two returns apart in this way. The observation space must be a Box.
func WrapIntrinsic(e env.Env, b *Bonus) (*IntrinsicEnv, error) {
	w, err := Wrap(e, b)
	if err != nil {
		return nil, err
	}
	return &IntrinsicEnv{Env: w}, nil
}

// IntrinsicEnv is an environment that reports the exploration bonus apart from
// its reward. Extrinsic and Intrinsic of the embedded Env hold the two returns
// of the episode in progress.
type IntrinsicEnv struct {
	*Env
	last float64
}

// Reset starts an episode of the inner environment.
func (w *IntrinsicEnv) Reset(rng *rand.Rand) ([]float64, error) {
	w.last = 0
	return w.Env.Reset(rng)
}

// Step steps the inner environment; its reward is left as it is, and the bonus
// of the next observation, times Coef, is kept for LastIntrinsic.
func (w *IntrinsicEnv) Step(action []float64) (env.Step, error) {
	st, add, err := w.step(action)
	w.last = add
	return st, err
}

// LastIntrinsic returns the bonus of the last step, times Coef; zero after a
// reset.
func (w *IntrinsicEnv) LastIntrinsic() float64 { return w.last }
