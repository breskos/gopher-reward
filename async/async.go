// Package async trains an actor-critic policy with asynchronous actors and one
// learner, corrected for the policy lag with V-trace (Espeholt et al. 2018).
//
// Actor goroutines each run their own environment with the latest snapshot of
// the policy they have taken and send fragments of Unroll steps, with the
// probability of every action under the snapshot that chose it. The learner
// takes Batch fragments at a time, computes V-trace targets with the current
// value network and the ratio of the current policy to the snapshot's, makes
// one step on the policy and the value network, and publishes a new snapshot.
// The lag of a fragment is the number of learner updates between its snapshot
// and the update that uses it; Result reports it.
//
// With one actor the run is reproducible for a seed only when the learner and
// the actor do not race, which they do; results therefore vary a little from
// run to run, with any number of actors. This is the price of asynchrony.
// For a reproducible run use package pg.
//
// Discrete action spaces and boxes. For a box the actor is a Gaussian policy: it
// outputs the mean and the log standard deviation of every dimension, as in
// package pg, and the sampled action is clipped to the box when the
// environment takes it; the ratio of V-trace uses the densities of the sample.
// Several machines are not supported.
package async

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/space"
)

// Iteration reports the progress after one update of the learner.
type Iteration struct {
	// Index counts the updates from 1.
	Index int
	// Steps is the number of environment steps the learner has received.
	Steps int
	// Episodes is the number of episodes that finished in the update's
	// fragments.
	Episodes int
	// MeanReturn is the mean return of those episodes, NaN when none did.
	MeanReturn float64
	// MaxLag is the largest policy lag among the update's fragments.
	MaxLag int
}

// Config configures a run. TotalSteps and a NewEnv function are required.
type Config struct {
	// TotalSteps is the number of environment steps over all actors.
	TotalSteps int
	// Actors is the number of actor goroutines. Default 4.
	Actors int
	// Unroll is the number of steps in a fragment. Default 32.
	Unroll int
	// Batch is the number of fragments per update. Default 4.
	Batch int
	// Hidden holds the hidden layers of both networks, tanh. Default {64, 64}.
	Hidden []int
	// Gamma is the discount. Default 0.99.
	Gamma float64
	// LearningRate is the Adam step size of both networks. Default 1e-3.
	LearningRate float64
	// EntropyCoef weights the entropy bonus. Default 0.01; negative turns it
	// off.
	EntropyCoef float64
	// RhoBar and CBar clip the importance ratios of V-trace. Default 1 and 1.
	RhoBar, CBar float64
	// MaxGradNorm clips the norm of each network's gradient. Default 0.5.
	MaxGradNorm float64
	// QueueSize is the number of fragments that may wait for the learner;
	// actors block when it is full. Default 2·Batch.
	QueueSize int
	// Seed drives the initialization and the actors' randomness.
	Seed uint64
	// Progress, when not nil, is called after every update, on the learner's
	// goroutine; a slow callback slows the learner and lets the lag grow.
	Progress func(Iteration)
}

func (c Config) withDefaults() (Config, error) {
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
	def(&c.Actors, 4)
	def(&c.Unroll, 32)
	def(&c.Batch, 4)
	def(&c.QueueSize, 2*c.Batch)
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	deff(&c.Gamma, 0.99)
	deff(&c.LearningRate, 1e-3)
	deff(&c.EntropyCoef, 0.01)
	deff(&c.RhoBar, 1)
	deff(&c.CBar, 1)
	deff(&c.MaxGradNorm, 0.5)
	if c.EntropyCoef < 0 {
		c.EntropyCoef = 0
	}
	switch {
	case c.TotalSteps <= 0:
		return c, errors.New("async: TotalSteps must be positive")
	case c.Actors < 1 || c.Unroll < 1 || c.Batch < 1 || c.QueueSize < 1:
		return c, errors.New("async: Actors, Unroll, Batch and QueueSize must be positive; 0 takes the defaults")
	case !(c.Gamma > 0 && c.Gamma <= 1):
		return c, fmt.Errorf("async: Gamma %v outside (0, 1]", c.Gamma)
	case !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0):
		return c, fmt.Errorf("async: LearningRate %v must be positive and finite", c.LearningRate)
	case !(c.RhoBar > 0) || !(c.CBar > 0):
		return c, errors.New("async: RhoBar and CBar must be positive; 1 is the usual value")
	}
	return c, nil
}

// Result holds the trained networks and what the run measured.
type Result struct {
	// Actor maps an observation to the probabilities of the actions, or for a
	// box to the mean and then the log standard deviation of every dimension;
	// Critic to the value.
	Actor, Critic *nn.Network
	// Steps is the number of environment steps over all actors; Updates the
	// number of learner updates.
	Steps, Updates int
	// Returns holds the return of every finished episode, in the order the
	// learner received them.
	Returns []float64
	// MeanLag and MaxLag are the mean and the largest policy lag of the
	// fragments, in learner updates.
	MeanLag float64
	MaxLag  int
	// Elapsed is the wall time of the run; StepsPerSecond the throughput.
	Elapsed        time.Duration
	StepsPerSecond float64

	box *space.Box // the action space of a continuous run, for Policy
}

// Policy returns the policy to deploy, in the form eval.Run takes: the most
// probable action of the actor, or for a box its mean clipped to the box (as
// pg.Mean). An observation the actor cannot take gives a nil action, which
// eval.Run reports as an error of the environment; for a box it gives zeros.
func (r *Result) Policy() eval.Policy {
	if r.box != nil {
		return pg.Mean(r.Actor, *r.box)
	}
	actor := r.Actor
	return func(obs []float64) []float64 {
		p, err := actor.Predict(obs)
		if err != nil {
			return nil
		}
		return []float64{float64(argmax(p))}
	}
}

// snapshot is a published copy of the policy.
type snapshot struct {
	net     *nn.Network
	version int
}

// step is one step of a fragment.
type step struct {
	obs, next  []float64
	action     int
	prob       float64   // under the snapshot that chose the action
	vec        []float64 // the sampled action of a box, before clipping
	logp       float64   // its log-density under the snapshot
	reward     float64
	terminated bool
	truncated  bool
}

// fragment is what an actor sends: steps taken with one snapshot, and the
// returns of the episodes that ended in it.
type fragment struct {
	steps   []step
	version int
	returns []float64
}

// Train runs the actors and the learner until TotalSteps steps are taken.
// newEnv makes the environment of each actor; it is called once per actor.
func Train(ctx context.Context, newEnv func() (env.Env, error), cfg Config) (*Result, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if newEnv == nil {
		return nil, errors.New("async: nil environment constructor")
	}
	envs := make([]env.Env, cfg.Actors)
	for i := range envs {
		if envs[i], err = newEnv(); err != nil {
			return nil, fmt.Errorf("async: environment %d: %w", i, err)
		}
	}
	var (
		outputs int
		outAct  = nn.Softmax
		box     *space.Box
	)
	switch sp := envs[0].ActionSpace().(type) {
	case space.Discrete:
		outputs = sp.N()
	case space.Box:
		outputs, outAct, box = 2*sp.Dim(), nn.Linear, &sp
	default:
		return nil, errors.New("async: the action space must be discrete or a box")
	}
	obsDim := envs[0].ObservationSpace().Dim()
	rng := rand.New(rand.NewPCG(cfg.Seed, 0xa5))
	actor, err := nn.New(nn.Config{Inputs: obsDim, Hidden: cfg.Hidden, Outputs: outputs, HiddenActivation: nn.Tanh, OutputActivation: outAct, Rand: rng})
	if err != nil {
		return nil, fmt.Errorf("async: actor: %w", err)
	}
	critic, err := nn.New(nn.Config{Inputs: obsDim, Hidden: cfg.Hidden, Outputs: 1, HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rng})
	must.OK(err) // the actor with the same layers was made

	actorStep := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}
	criticStep := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}

	var mu sync.RWMutex
	snap := snapshot{net: actor.Clone()}
	latest := func() snapshot {
		mu.RLock()
		defer mu.RUnlock()
		return snap
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	queue := make(chan fragment, cfg.QueueSize)
	errs := make(chan error, cfg.Actors)
	var budget sync.Mutex
	taken := 0
	// claim reserves up to n steps of the budget and returns how many.
	claim := func(n int) int {
		budget.Lock()
		defer budget.Unlock()
		n = min(n, cfg.TotalSteps-taken)
		taken += n
		return n
	}
	var wg sync.WaitGroup
	for i, e := range envs {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := runActor(runCtx, e, rand.New(rand.NewPCG(cfg.Seed, uint64(i)+1)), latest, claim, cfg.Unroll, box, queue); err != nil {
				errs <- fmt.Errorf("async: actor %d: %w", i, err)
				cancel()
			}
		}()
	}
	go func() {
		wg.Wait()
		close(queue)
	}()

	res := &Result{box: box}
	start := time.Now()
	lagSum, fragments := 0, 0
	var batch []fragment
	learn := func() error {
		if len(batch) == 0 {
			return nil
		}
		it := Iteration{MeanReturn: math.NaN()}
		sum := 0.0
		for _, f := range batch {
			lag := res.Updates - f.version
			lagSum += lag
			fragments++
			res.MaxLag = max(res.MaxLag, lag)
			it.MaxLag = max(it.MaxLag, lag)
			it.Episodes += len(f.returns)
			for _, r := range f.returns {
				sum += r
			}
		}
		if err := update(batch, actor, critic, actorStep, criticStep, cfg, box); err != nil {
			return err
		}
		res.Updates++
		if cfg.Progress != nil {
			it.Index, it.Steps = res.Updates, res.Steps
			if it.Episodes > 0 {
				it.MeanReturn = sum / float64(it.Episodes)
			}
			cfg.Progress(it)
		}
		mu.Lock()
		snap = snapshot{net: actor.Clone(), version: res.Updates}
		mu.Unlock()
		batch = batch[:0]
		return nil
	}
	for f := range queue {
		res.Steps += len(f.steps)
		res.Returns = append(res.Returns, f.returns...)
		batch = append(batch, f)
		if len(batch) == cfg.Batch {
			if err := learn(); err != nil {
				cancel()
				for range queue {
				}
				return res, err
			}
		}
	}
	select {
	case err := <-errs:
		return res, err
	default:
	}
	if err := ctx.Err(); err != nil {
		return res, err
	}
	if err := learn(); err != nil {
		return res, err
	}
	res.Actor, res.Critic = actor, critic
	if fragments > 0 {
		res.MeanLag = float64(lagSum) / float64(fragments)
	}
	res.Elapsed = time.Since(start)
	res.StepsPerSecond = float64(res.Steps) / math.Max(res.Elapsed.Seconds(), 1e-9)
	return res, nil
}

// runActor plays fragments with the latest snapshot until the budget is spent.
func runActor(ctx context.Context, e env.Env, rng *rand.Rand, latest func() snapshot, claim func(int) int, unroll int, box *space.Box, queue chan<- fragment) error {
	obs, err := e.Reset(rng)
	if err != nil {
		return err
	}
	ret := 0.0
	for {
		n := claim(unroll)
		if n == 0 {
			return nil
		}
		s := latest()
		f := fragment{version: s.version, steps: make([]step, 0, n)}
		for range n {
			p, err := s.net.Predict(obs)
			if err != nil {
				return err
			}
			var (
				a    int
				vec  []float64
				lp   float64
				move []float64
			)
			if box != nil {
				vec = sampleGaussian(rng, p)
				lp = gaussianLogp(p, vec)
				move = clipToBox(vec, *box)
			} else {
				a = sample(rng, p)
				move = []float64{float64(a)}
			}
			st, err := e.Step(move)
			if err != nil {
				return err
			}
			ret += st.Reward
			stp := step{
				obs: append([]float64(nil), obs...), next: append([]float64(nil), st.Observation...), action: a,
				vec: vec, logp: lp, reward: st.Reward, terminated: st.Terminated, truncated: st.Truncated,
			}
			if box == nil {
				stp.prob = math.Max(p[a], 1e-12)
			}
			f.steps = append(f.steps, stp)
			obs = st.Observation
			if st.Done() {
				f.returns = append(f.returns, ret)
				ret = 0
				if obs, err = e.Reset(rng); err != nil {
					return err
				}
			}
		}
		select {
		case queue <- f:
		case <-ctx.Done():
			return nil
		}
	}
}

// vtrace returns the V-trace value targets and the policy-gradient advantages
// of one fragment. values[t] is V(obs_t), nextValues[t] is V(next_t), and
// ratios[t] is π(a_t|x_t)/μ(a_t|x_t).
func vtrace(steps []step, values, nextValues, ratios []float64, gamma, rhoBar, cBar float64) (vs, adv []float64) {
	n := len(steps)
	vs = make([]float64, n)
	adv = make([]float64, n)
	carry := 0.0 // vs_{t+1} − V(x_{t+1}) within an episode
	for t := n - 1; t >= 0; t-- {
		rho := math.Min(rhoBar, ratios[t])
		c := math.Min(cBar, ratios[t])
		s := steps[t]
		boot := gamma * nextValues[t]
		if s.terminated {
			boot = 0
		}
		cont := t < n-1 && !s.terminated && !s.truncated
		if !cont {
			carry = 0
		}
		delta := rho * (s.reward + boot - values[t])
		vs[t] = values[t] + delta + gamma*c*carry
		// The advantage uses vs_{t+1} where the episode continues in the
		// fragment, the bootstrap value otherwise.
		next := boot
		if cont {
			next = gamma * vs[t+1]
		}
		adv[t] = rho * (s.reward + next - values[t])
		carry = vs[t] - values[t]
	}
	return vs, adv
}

// update makes one step on both networks from a batch of fragments.
func update(batch []fragment, actor, critic *nn.Network, actorStep, criticStep nn.Step, cfg Config, box *space.Box) error {
	var xs [][]float64
	var acts []int
	var vecs [][]float64
	var vsAll, advAll []float64
	for _, f := range batch {
		n := len(f.steps)
		values := make([]float64, n)
		next := make([]float64, n)
		ratios := make([]float64, n)
		for t, s := range f.steps {
			// The actor read s.obs when it chose the action, so it has the
			// right size; the next observation of a final step was not read.
			v, err := critic.Predict(s.obs)
			must.OK(err)
			p, err := actor.Predict(s.obs)
			must.OK(err)
			nv, err := critic.Predict(s.next)
			if err != nil {
				return fmt.Errorf("async: next observation: %w", err)
			}
			values[t], next[t] = v[0], nv[0]
			if box != nil {
				ratios[t] = math.Exp(gaussianLogp(p, s.vec) - s.logp)
				vecs = append(vecs, s.vec)
			} else {
				ratios[t] = math.Max(p[s.action], 1e-12) / s.prob
			}
			xs = append(xs, s.obs)
			acts = append(acts, s.action)
		}
		vs, adv := vtrace(f.steps, values, next, ratios, cfg.Gamma, cfg.RhoBar, cfg.CBar)
		vsAll = append(vsAll, vs...)
		advAll = append(advAll, adv...)
	}
	actorGrad := func(k int, y, dz []float64) float64 {
		if box != nil {
			return gaussianGrad(y, vecs[k], advAll[k], cfg.EntropyCoef, dz)
		}
		// Descend on −A·log π(a) − β·H(π), with the gradient with respect to
		// the logits: −A·(onehot(a) − y) and β·y_i·(log y_i + H).
		h := 0.0
		for _, p := range y {
			if p > 0 {
				h -= p * math.Log(p)
			}
		}
		for i, p := range y {
			ind := 0.0
			if i == acts[k] {
				ind = 1
			}
			dz[i] = -advAll[k] * (ind - p)
			if p > 0 {
				dz[i] += cfg.EntropyCoef * p * (math.Log(p) + h)
			}
		}
		return -advAll[k]*math.Log(math.Max(y[acts[k]], 1e-12)) - cfg.EntropyCoef*h
	}
	_, err := actor.TrainBatchGradient(xs, actorGrad, actorStep)
	if err != nil {
		return fmt.Errorf("async: actor: %w", err)
	}
	_, err = critic.TrainBatchGradient(xs, func(k int, y, dz []float64) float64 {
		d := y[0] - vsAll[k]
		dz[0] = d
		return 0.5 * d * d
	}, criticStep)
	if err != nil {
		return fmt.Errorf("async: critic: %w", err)
	}
	return nil
}

func sample(rng *rand.Rand, p []float64) int {
	u := rng.Float64()
	for a, v := range p {
		if u < v {
			return a
		}
		u -= v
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
