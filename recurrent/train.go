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

// Policy is a trained recurrent policy: it reads one observation at a time and
// keeps its state across the steps of an episode.
type Policy interface {
	NewState() State
	Step(s State, x []float64) ([]float64, State, error)
}

// Iteration reports the progress after one update of Train.
type Iteration struct {
	// Index counts the updates from 1.
	Index int
	// Steps is the number of environment steps so far.
	Steps int
	// MeanReturn is the mean return of the episodes of the update.
	MeanReturn float64
}

// Config configures the recurrent PPO. The zero value is not usable: TotalSteps
// is required. Other zero fields take the defaults.
type Config struct {
	// TotalSteps is the number of environment steps to train for; required.
	TotalSteps int
	// Cell selects the recurrent layer: "gru" (default) or "lstm".
	Cell string
	// Hidden is the size of the recurrent state. Default 32.
	Hidden int
	// EpisodesPerUpdate is the number of episodes collected per update. Default 16.
	EpisodesPerUpdate int
	// Epochs is the number of passes over each batch. Default 4.
	Epochs int
	// MiniBatch is the number of episodes per gradient step. Default 4.
	MiniBatch int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Lambda is the GAE parameter. Default 0.95.
	Lambda float64
	// ClipEpsilon is the PPO clipping range. Default 0.2.
	ClipEpsilon float64
	// LearningRate is the Adam step size. Default 3e-3.
	LearningRate float64
	// EntropyCoef weights the entropy bonus. Default 0.01; negative disables it.
	EntropyCoef float64
	// MaxGradNorm clips the norm of each network's gradient. Default 0.5.
	MaxGradNorm float64
	// Seed drives the sampling, the initialization and the environment resets.
	Seed uint64
	// Progress, when not nil, is called after every update. It runs on the
	// training goroutine; a slow callback slows the run.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// updates and passes it to OnCheckpoint. Resume continues the run from it.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

// Result holds the trained policy.
type Result struct {
	// Net is the trained network, a *GRU or a *LSTM; export.SaveGRU and
	// export.SaveLSTM write it. Policy acts with it.
	Net Policy
	// Steps is the number of environment steps taken.
	Steps int
	// Returns holds the return of every episode, in order.
	Returns []float64
	// LogStd holds the log standard deviations of a Gaussian policy, one per action
	// dimension; it is nil for discrete actions. Low and High are the action box
	// of a Gaussian policy, and Policy clips the means to it.
	LogStd    []float64
	Low, High []float64
	updates   int // the number of updates, for Progress
}

func (c Config) withDefaults() (Config, error) {
	if c.TotalSteps <= 0 {
		return c, errors.New("recurrent: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Cell == "" {
		c.Cell = "gru"
	}
	if c.Cell != "gru" && c.Cell != "lstm" {
		return c, fmt.Errorf("recurrent: unknown cell %q, want gru or lstm; there is no default, set Cell explicitly", c.Cell)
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
	def(&c.EpisodesPerUpdate, 16)
	def(&c.Epochs, 4)
	def(&c.MiniBatch, 4)
	deff(&c.Gamma, 0.99)
	deff(&c.Lambda, 0.95)
	deff(&c.ClipEpsilon, 0.2)
	deff(&c.LearningRate, 3e-3)
	deff(&c.EntropyCoef, 0.01)
	deff(&c.MaxGradNorm, 0.5)
	if c.EntropyCoef < 0 {
		c.EntropyCoef = 0
	}
	if c.CheckpointEvery < 0 {
		return c, errors.New("recurrent: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if c.CheckpointEvery > 0 && c.OnCheckpoint == nil {
		return c, errors.New("recurrent: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	if c.Hidden < 1 || c.EpisodesPerUpdate < 1 || c.Epochs < 1 || c.MiniBatch < 1 {
		return c, errors.New("recurrent: Hidden, EpisodesPerUpdate, Epochs and MiniBatch must be positive; the hidden size, the episodes per update, the passes over them and the minibatch size")
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) || !(c.Lambda >= 0 && c.Lambda <= 1) {
		return c, errors.New("recurrent: Gamma must be in (0, 1] and Lambda in [0, 1]; gamma is the discount and lambda the GAE smoothing")
	}
	if !(c.ClipEpsilon > 0 && c.ClipEpsilon < 1) {
		return c, errors.New("recurrent: ClipEpsilon must be in (0, 1); 0.2 is the usual PPO value")
	}
	return c, nil
}

// step is one decision of an episode.
type step struct {
	obs    []float64
	action int
	logp   float64 // log-probability of the action when it was taken
	reward float64
}

// newCell returns a fresh cell of the configured kind.
func newCell(kind string, in, hidden, out int, rng *rand.Rand) (cell, error) {
	if kind == "lstm" {
		return NewLSTM(in, hidden, out, rng)
	}
	return NewGRU(in, hidden, out, rng)
}

// rollout plays one episode with the stochastic policy.
func rollout(e env.Env, pol cell, rng *rand.Rand) ([]step, error) {
	obs, err := e.Reset(rng)
	if err != nil {
		return nil, err
	}
	var ep []step
	s := pol.newState()
	for {
		y, next, err := pol.step(s, obs)
		if err != nil {
			return nil, err
		}
		s = next
		p := softmax(y)
		a := sampleIndex(rng, p)
		st, err := e.Step([]float64{float64(a)})
		if err != nil {
			return nil, fmt.Errorf("recurrent: step: %w", err)
		}
		ep = append(ep, step{obs: obs, action: a, logp: math.Log(math.Max(p[a], 1e-12)), reward: st.Reward})
		if st.Done() {
			return ep, nil
		}
		obs = st.Observation
	}
}

// Train trains a recurrent policy with PPO. The action space is discrete (a
// softmax policy) or a Box (a Gaussian policy with a learned standard deviation).
// Each update collects EpisodesPerUpdate episodes with the current policy, computes
// advantages with GAE from a recurrent critic, and then makes Epochs passes of
// clipped policy-gradient and value steps over minibatches of whole episodes,
// back-propagated through time.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	return train(ctx, e, cfg, nil)
}

// Resume continues the run of the checkpoint with the same configuration and an
// environment of the same kind, and gives the same result as a run that was
// never interrupted.
func Resume(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("recurrent: Resume needs a checkpoint; use Train to start a run")
	}
	return train(ctx, e, cfg, from)
}

func train(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if e == nil {
		return nil, errors.New("recurrent: Train needs an environment; pass the environment to learn in")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if box, ok := e.ActionSpace().(space.Box); ok {
		return trainBox(ctx, e, box, cfg, from)
	}
	d, ok := e.ActionSpace().(space.Discrete)
	if !ok {
		return nil, errors.New("recurrent: the action space must be discrete or a Box; other spaces are not supported")
	}
	src := rand.NewPCG(cfg.Seed, 11)
	rng := rand.New(src)
	obs0, err := e.Reset(rng)
	if err != nil {
		return nil, fmt.Errorf("recurrent: reset: %w", err)
	}
	pol, err := newCell(cfg.Cell, len(obs0), cfg.Hidden, d.N(), rng)
	if err != nil {
		return nil, err
	}
	val, err := newCell(cfg.Cell, len(obs0), cfg.Hidden, 1, rng)
	if err != nil {
		return nil, err
	}
	polOpt := newAdam(pol, cfg.LearningRate)
	valOpt := newAdam(val, cfg.LearningRate)

	res := &Result{Net: pol.(Policy)}
	r := run{cell: cfg.Cell, pol: pol, val: val, polOpt: polOpt, valOpt: valOpt, src: src, res: res}
	if from != nil {
		if err := r.restore(from, cfg); err != nil {
			return nil, err
		}
	}
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		eps := make([][]step, 0, cfg.EpisodesPerUpdate)
		n := 0
		for range cfg.EpisodesPerUpdate {
			ep, err := rollout(e, pol, rng)
			if err != nil {
				return res, err
			}
			ret := 0.0
			for _, s := range ep {
				ret += s.reward
			}
			res.Returns = append(res.Returns, ret)
			eps = append(eps, ep)
			n += len(ep)
		}
		res.Steps += n
		if err := update(eps, n, pol, val, cfg, polOpt, valOpt, rng); err != nil {
			return res, err
		}
		if err := r.after(cfg, len(eps)); err != nil {
			return res, err
		}
	}
	return res, nil
}

// batchItem holds one episode's advantages and returns.
type batchItem struct {
	adv, ret []float64
}

// update runs the PPO epochs on a batch of episodes with n steps in total.
func update(eps [][]step, n int, pol, val cell, cfg Config, polOpt, valOpt *adam, rng *rand.Rand) error {
	items := make([]batchItem, len(eps))
	var sum, sumSq float64
	for i, ep := range eps {
		vt, err := val.forward(observations(ep))
		if err != nil {
			return err
		}
		items[i] = gae(ep, vt.Output, cfg.Gamma, cfg.Lambda)
		for _, a := range items[i].adv {
			sum += a
			sumSq += a * a
		}
	}
	mean := sum / float64(n)
	std := math.Sqrt(math.Max(sumSq/float64(n)-mean*mean, 1e-12))
	for i := range items {
		for k := range items[i].adv {
			items[i].adv[k] = (items[i].adv[k] - mean) / std
		}
	}

	order := make([]int, len(eps))
	for i := range order {
		order[i] = i
	}
	for range cfg.Epochs {
		rng.Shuffle(len(order), func(a, b int) { order[a], order[b] = order[b], order[a] })
		for start := 0; start < len(order); start += cfg.MiniBatch {
			end := min(start+cfg.MiniBatch, len(order))
			m := 0
			for _, i := range order[start:end] {
				m += len(eps[i])
			}
			polGrads := pol.newGrads()
			valGrads := val.newGrads()
			for _, i := range order[start:end] {
				if err := episodeGrads(eps[i], items[i], pol, val, cfg, m, polGrads, valGrads); err != nil {
					return err
				}
			}
			polOpt.step(polGrads, cfg.MaxGradNorm)
			valOpt.step(valGrads, cfg.MaxGradNorm)
		}
	}
	return nil
}

// episodeGrads adds the PPO policy gradient and the value gradient of one episode
// to polGrads and valGrads; m is the number of steps in the minibatch.
func episodeGrads(ep []step, item batchItem, pol, val cell, cfg Config, m int, polGrads, valGrads cell) error {
	obs := observations(ep)
	pt, err := pol.forward(obs)
	if err != nil {
		return err
	}
	dPol := make([][]float64, len(ep))
	for k, s := range ep {
		p := softmax(pt.Output[k])
		logp := math.Log(math.Max(p[s.action], 1e-12))
		r := math.Exp(logp - s.logp)
		dPol[k] = ppoGrad(p, s.action, item.adv[k], r, cfg.ClipEpsilon, cfg.EntropyCoef)
		for a := range dPol[k] {
			dPol[k][a] /= float64(m)
		}
	}
	if err := pt.Backward(dPol, polGrads); err != nil {
		return err
	}
	vt, err := val.forward(obs)
	if err != nil {
		return err
	}
	dVal := make([][]float64, len(ep))
	for k := range ep {
		dVal[k] = []float64{(vt.Output[k][0] - item.ret[k]) / float64(m)}
	}
	return vt.Backward(dVal, valGrads)
}

// gae returns the GAE advantages and the value targets of one episode. values
// holds the critic's estimate at every step; after the last step the value is 0.
func gae(ep []step, values [][]float64, gamma, lambda float64) batchItem {
	T := len(ep)
	adv := make([]float64, T)
	ret := make([]float64, T)
	last := 0.0
	for k := T - 1; k >= 0; k-- {
		next := 0.0
		if k+1 < T {
			next = values[k+1][0]
		}
		delta := ep[k].reward + gamma*next - values[k][0]
		last = delta + gamma*lambda*last
		adv[k] = last
		ret[k] = last + values[k][0]
	}
	return batchItem{adv: adv, ret: ret}
}

// ppoGrad returns d(loss)/d(logits) of one step for the PPO loss
// −min(r·A, clip(r)·A) − β·H, where r is the probability ratio of the action.
func ppoGrad(p []float64, a int, adv, r, eps, beta float64) []float64 {
	// The clipped term is the minimum when the ratio has moved past the clip in
	// the direction of the advantage: then there is no gradient.
	active := !((adv >= 0 && r > 1+eps) || (adv < 0 && r < 1-eps))
	h := 0.0
	for _, v := range p {
		if v > 0 {
			h -= v * math.Log(v)
		}
	}
	coef := 0.0
	if active {
		coef = -adv * r
	}
	dz := make([]float64, len(p))
	for i, pi := range p {
		ind := 0.0
		if i == a {
			ind = 1
		}
		dz[i] = coef*(ind-pi) + beta*pi*(math.Log(math.Max(pi, 1e-12))+h)
	}
	return dz
}

// evaluate plays episodes with the greedy policy (the most probable action, or
// the mean action clipped to the box) and returns the mean return. The tests and
// gates of the package use it, so that their recorded results stay the same;
// users run eval.RunStateful with the Policy of a result.
func evaluate(e env.Env, pol Policy, episodes int, seed uint64) (float64, error) {
	rng := rand.New(rand.NewPCG(seed, 13))
	if box, ok := e.ActionSpace().(space.Box); ok {
		return evaluateBox(e, pol, box, episodes, rng)
	}
	total := 0.0
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			return 0, err
		}
		s := pol.NewState()
		for {
			y, next, err := pol.Step(s, obs)
			if err != nil {
				return 0, err
			}
			s = next
			st, err := e.Step([]float64{float64(argmax(y))})
			if err != nil {
				return 0, err
			}
			total += st.Reward
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return total / float64(episodes), nil
}

func observations(ep []step) [][]float64 {
	xs := make([][]float64, len(ep))
	for k, s := range ep {
		xs[k] = s.obs
	}
	return xs
}

func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	p := make([]float64, len(z))
	sum := 0.0
	for i, v := range z {
		p[i] = math.Exp(v - m)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

func sampleIndex(rng *rand.Rand, p []float64) int {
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

func argmax(v []float64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// adam is the Adam optimizer for the parameters of one cell.
type adam struct {
	g    cell
	lr   float64
	t    int
	m, v [][]float64
}

const (
	adamB1  = 0.9
	adamB2  = 0.999
	adamEps = 1e-8
)

func newAdam(g cell, lr float64) *adam {
	a := &adam{g: g, lr: lr}
	for _, t := range g.tensors() {
		a.m = append(a.m, make([]float64, len(*t)))
		a.v = append(a.v, make([]float64, len(*t)))
	}
	return a
}

// step applies one Adam update with gradients grads, first clipped to the global
// norm maxNorm.
func (a *adam) step(grads cell, maxNorm float64) {
	gt := grads.tensors()
	sq := 0.0
	for _, t := range gt {
		for _, v := range *t {
			sq += v * v
		}
	}
	scale := 1.0
	if norm := math.Sqrt(sq); maxNorm > 0 && norm > maxNorm {
		scale = maxNorm / norm
	}
	a.t++
	c1 := 1 - math.Pow(adamB1, float64(a.t))
	c2 := 1 - math.Pow(adamB2, float64(a.t))
	for ti, p := range a.g.tensors() {
		for i := range *p {
			gr := (*gt[ti])[i] * scale
			a.m[ti][i] = adamB1*a.m[ti][i] + (1-adamB1)*gr
			a.v[ti][i] = adamB2*a.v[ti][i] + (1-adamB2)*gr*gr
			mh := a.m[ti][i] / c1
			vh := a.v[ti][i] / c2
			(*p)[i] -= a.lr * mh / (math.Sqrt(vh) + adamEps)
		}
	}
}

// reportIteration counts the update and calls progress, when it is not nil,
// with the mean return of the last episodes of res.Returns.
func reportIteration(progress func(Iteration), res *Result, episodes int) {
	res.updates++
	if progress == nil {
		return
	}
	sum := 0.0
	for _, r := range res.Returns[len(res.Returns)-episodes:] {
		sum += r
	}
	progress(Iteration{Index: res.updates, Steps: res.Steps, MeanReturn: sum / float64(episodes)})
}
