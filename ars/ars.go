// Package ars implements augmented random search (Mania, Guy and Recht, 2018),
// a gradient-free method for small deterministic policies. Each iteration draws
// random directions, evaluates the policy perturbed by plus and minus each
// direction, and moves the parameters along the best directions, scaled by the
// spread of their returns. The observations are normalized with running
// statistics, which are merged once per iteration in a fixed order, so a run is
// reproducible and does not depend on how many workers evaluate it.
//
// The candidates of an iteration run in parallel, one goroutine per environment
// of the caller. Every environment is used by one goroutine at a time.
package ars

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"sync"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/space"
)

// Config configures a run. Zero fields take the defaults given below.
type Config struct {
	// Directions is the number of random directions per iteration; each one is
	// evaluated with a plus and a minus perturbation. Default 16.
	Directions int
	// Top is the number of best directions that move the parameters. Default
	// Directions/2.
	Top int
	// StepSize scales the update. Default 0.02.
	StepSize float64
	// Noise is the size of the perturbations. Default 0.03.
	Noise float64
	// Hidden holds the neurons of the hidden layers of the policy. Nil makes a
	// linear policy, which starts at zero as in the ARS paper and is enough for
	// the classic control tasks with a discrete action space; the pendulum
	// needs hidden layers, which start from random weights.
	Hidden []int
	// Iterations is the number of updates. Default 100.
	Iterations int
	// MaxEpisodeSteps stops an episode that the environment does not end. Default 1000.
	MaxEpisodeSteps int
	// Rollouts is the number of episodes per candidate, each from its own start
	// state. The return of a candidate is the mean over them. The start states
	// of an iteration are the same for the plus and the minus candidate of every
	// direction, so the difference still measures the policies. Default 1.
	Rollouts int
	// MinSpread is the least spread of the top returns that scales the update.
	// A smaller spread, which happens when the search has converged, would
	// make the step very large, so the spread is raised to this value. Zero
	// keeps the plain spread. Default 0.
	MinSpread float64
	// Seed drives the initial policy, the directions and the episode resets.
	Seed uint64
	// Progress, when not nil, is called after every update.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// updates and passes it to OnCheckpoint. Resume continues the run from it.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

// Iteration reports the progress after one update.
type Iteration struct {
	// Index counts the updates from 1.
	Index int
	// Steps is the number of environment steps so far.
	Steps int
	// MeanReturn is the mean return of the episodes of the iteration, all
	// perturbed policies included.
	MeanReturn float64
}

// Result is the outcome of a run.
type Result struct {
	// Actor is the trained policy network. It takes the normalized observation;
	// use Policy for the whole policy.
	Actor *nn.Network
	// Mean and Std normalize the observations: the running statistics after the
	// last update.
	Mean, Std []float64
	// Steps is the number of environment steps taken.
	Steps int

	discrete  bool
	low, high []float64
}

// Policy returns the deterministic policy of the result in the form eval.Run
// takes. The observation is normalized and passed through the network; the
// action is the best discrete action, or the output clipped to the box.
func (r *Result) Policy() eval.Policy {
	return func(obs []float64) []float64 {
		y, err := r.Actor.Predict(normalize(obs, r.Mean, r.Std))
		if err != nil {
			return zeroAction(r)
		}
		return actionOf(y, r.discrete, r.low, r.high)
	}
}

// Train runs augmented random search on the environments, one per worker. All
// environments must share their spaces. A discrete action space has one output
// per action; a Box has one output per action dimension, clipped to the bounds.
func Train(ctx context.Context, workers []env.Env, cfg Config) (*Result, error) {
	return run(ctx, workers, cfg, nil)
}

// Resume continues the run of the checkpoint with the same configuration and
// environments of the same kind, and gives the same result as a run that was
// never interrupted: every episode starts from a reset drawn from the seed and
// the iteration, so no state of the environments is needed.
func Resume(ctx context.Context, workers []env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("ars: Resume needs a checkpoint; use Train to start a run")
	}
	return run(ctx, workers, cfg, from)
}

func run(ctx context.Context, workers []env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if len(workers) == 0 {
		return nil, errors.New("ars: at least one environment is needed; pass one environment per worker")
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	res := &Result{}
	var outDim int
	switch sp := workers[0].ActionSpace().(type) {
	case space.Discrete:
		outDim, res.discrete = sp.N(), true
	case space.Box:
		outDim, res.low, res.high = sp.Dim(), sp.Low(), sp.High()
	default:
		return nil, errors.New("ars: the action space must be discrete or a Box")
	}
	obsDim := workers[0].ObservationSpace().Dim()

	src := rand.NewPCG(cfg.Seed, 1)
	rng := rand.New(src)
	net, err := newPolicy(obsDim, outDim, cfg.Hidden, rng)
	if err != nil {
		return nil, fmt.Errorf("ars: policy: %w", err)
	}
	theta := params(net)
	if len(cfg.Hidden) == 0 {
		// A linear policy starts at zero, as in the ARS paper. From random
		// weights one action can be preferred by far more than the
		// perturbations change, so that every candidate plays the same and the
		// update is zero for good.
		clear(theta)
		setParams(net, theta)
	}
	running := newStats(obsDim)
	first := 1
	if from != nil {
		if net, running, err = from.restore(net, obsDim, outDim, cfg, src); err != nil {
			return nil, err
		}
		theta = params(net)
		res.Steps = from.Steps
		first = from.Iterations + 1
	}
	res.Actor = net
	candidates := make([]*nn.Network, len(workers))
	for w := range candidates {
		candidates[w] = net.Clone()
	}
	res.Mean, res.Std = running.meanStd()

	twoN := 2 * cfg.Directions
	for iter := first; iter <= cfg.Iterations; iter++ {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		dirs := make([][]float64, cfg.Directions)
		for k := range dirs {
			dirs[k] = make([]float64, len(theta))
			for j := range dirs[k] {
				dirs[k][j] = rng.NormFloat64()
			}
		}

		outcomes := make([]outcome, twoN)
		err := evaluate(workers, candidates, theta, dirs, cfg, iter, res.Mean, res.Std, res.discrete, res.low, res.high, outcomes)
		if err != nil {
			return res, err
		}

		// Rank the directions by the better of their two returns, and move
		// along the best ones with the spread of their returns as the scale.
		order := make([]int, cfg.Directions)
		for k := range order {
			order[k] = k
		}
		best := func(k int) float64 { return math.Max(outcomes[2*k].ret, outcomes[2*k+1].ret) }
		sort.SliceStable(order, func(a, b int) bool { return best(order[a]) > best(order[b]) })
		top := order[:cfg.Top]

		var rewards []float64
		for _, k := range top {
			rewards = append(rewards, outcomes[2*k].ret, outcomes[2*k+1].ret)
		}
		sigma := std(rewards)
		if sigma == 0 {
			sigma = 1
		}
		sigma = math.Max(sigma, cfg.MinSpread)
		step := make([]float64, len(theta))
		for _, k := range top {
			diff := outcomes[2*k].ret - outcomes[2*k+1].ret
			for j := range step {
				step[j] += diff * dirs[k][j]
			}
		}
		scale := cfg.StepSize / (float64(cfg.Top) * sigma)
		for j := range theta {
			theta[j] += scale * step[j]
		}
		setParams(net, theta)

		sum := 0.0
		for c := range outcomes {
			running.merge(outcomes[c].seen)
			res.Steps += outcomes[c].steps
			sum += outcomes[c].ret
		}
		res.Mean, res.Std = running.meanStd()

		if cfg.Progress != nil {
			cfg.Progress(Iteration{Index: iter, Steps: res.Steps, MeanReturn: sum / float64(twoN)})
		}
		if cfg.CheckpointEvery > 0 && iter%cfg.CheckpointEvery == 0 {
			if err := cfg.OnCheckpoint(newCheckpoint(iter, res.Steps, net, running, src)); err != nil {
				return res, err
			}
		}
	}
	return res, nil
}

// outcome is the result of one perturbed policy on one episode.
type outcome struct {
	ret   float64
	steps int
	seen  *stats
}

// evaluate runs the 2·Directions candidates in parallel, one goroutine per
// environment, and stores their outcomes by candidate index. The normalization
// is read but not written while the candidates run.
func evaluate(workers []env.Env, candidates []*nn.Network, theta []float64, dirs [][]float64,
	cfg Config, iter int, mean, sd []float64, discrete bool, low, high []float64, outcomes []outcome) error {
	var (
		wg   sync.WaitGroup
		mu   sync.Mutex
		errs []error
	)
	for w := range workers {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			cand := candidates[w]
			p := make([]float64, len(theta))
			for c := w; c < len(outcomes); c += len(workers) {
				k, sign := c/2, 1.0
				if c%2 == 1 {
					sign = -1
				}
				for j := range p {
					p[j] = theta[j] + sign*cfg.Noise*dirs[k][j]
				}
				setParams(cand, p)
				run := episodeRun{env: workers[w], pol: cand, mean: mean, sd: sd,
					discrete: discrete, low: low, high: high, maxSteps: cfg.MaxEpisodeSteps}
				agg := outcome{seen: newStats(len(mean))}
				for r := range cfg.Rollouts {
					// The rollouts of one iteration share their random numbers across
					// the candidates, so the difference of two candidates comes from
					// the policies, not the resets.
					rng := rand.New(rand.NewPCG(cfg.Seed, uint64(iter)*uint64(cfg.Rollouts)+uint64(r)))
					o, err := run.episode(rng)
					if err != nil {
						mu.Lock()
						errs = append(errs, err)
						mu.Unlock()
						return
					}
					agg.ret += o.ret
					agg.steps += o.steps
					agg.seen.merge(o.seen)
				}
				agg.ret /= float64(cfg.Rollouts)
				outcomes[c] = agg
			}
		}(w)
	}
	wg.Wait()
	if len(errs) > 0 {
		return errs[0]
	}
	return nil
}

// episodeRun is one episode of a candidate policy on one environment.
type episodeRun struct {
	env       env.Env
	pol       *nn.Network
	mean, sd  []float64
	discrete  bool
	low, high []float64
	maxSteps  int
}

// episode runs the policy for one episode and returns its outcome, including
// the observations it saw.
func (r episodeRun) episode(rng *rand.Rand) (outcome, error) {
	seen := newStats(len(r.mean))
	obs, err := r.env.Reset(rng)
	if err != nil {
		return outcome{}, fmt.Errorf("ars: reset: %w", err)
	}
	o := outcome{seen: seen}
	for range r.maxSteps {
		seen.add(obs)
		y, err := r.pol.Predict(normalize(obs, r.mean, r.sd))
		if err != nil {
			return outcome{}, fmt.Errorf("ars: policy: %w", err)
		}
		st, err := r.env.Step(actionOf(y, r.discrete, r.low, r.high))
		if err != nil {
			return outcome{}, fmt.Errorf("ars: step: %w", err)
		}
		o.ret += st.Reward
		o.steps++
		if st.Done() {
			break
		}
		obs = st.Observation
	}
	return o, nil
}

// actionOf maps the network output to an action: the index of the largest
// output for a discrete space, the output clipped to the bounds for a Box.
func actionOf(y []float64, discrete bool, low, high []float64) []float64 {
	if discrete {
		return []float64{float64(nn.ArgMax(y))}
	}
	out := make([]float64, len(y))
	for j := range y {
		out[j] = math.Min(math.Max(y[j], low[j]), high[j])
	}
	return out
}

// zeroAction is the action for an observation the policy cannot take.
func zeroAction(r *Result) []float64 {
	if r.discrete {
		return []float64{0}
	}
	return make([]float64, len(r.low))
}

func (c Config) withDefaults() (Config, error) {
	if c.Directions == 0 {
		c.Directions = 16
	}
	if c.Top == 0 {
		c.Top = c.Directions / 2
	}
	if c.StepSize == 0 {
		c.StepSize = 0.02
	}
	if c.Noise == 0 {
		c.Noise = 0.03
	}
	if c.Iterations == 0 {
		c.Iterations = 100
	}
	if c.MaxEpisodeSteps == 0 {
		c.MaxEpisodeSteps = 1000
	}
	if c.Rollouts == 0 {
		c.Rollouts = 1
	}
	switch {
	case c.Directions < 1:
		return c, errors.New("ars: Directions must be positive; 16 is the default")
	case c.Top < 1 || c.Top > c.Directions:
		return c, errors.New("ars: Top must be in [1, Directions]; Directions/2 is the default")
	case !(c.StepSize > 0) || math.IsInf(c.StepSize, 0):
		return c, errors.New("ars: StepSize must be positive and finite; 0.02 is the default")
	case !(c.Noise > 0) || math.IsInf(c.Noise, 0):
		return c, errors.New("ars: Noise must be positive and finite; 0.03 is the default")
	case c.Iterations < 1:
		return c, errors.New("ars: Iterations must be positive; 100 is the default")
	case c.MaxEpisodeSteps < 1:
		return c, errors.New("ars: MaxEpisodeSteps must be positive; 1000 is the default")
	case c.MinSpread < 0 || math.IsInf(c.MinSpread, 0) || math.IsNaN(c.MinSpread):
		return c, errors.New("ars: MinSpread must be finite and not negative; 0 keeps the plain spread")
	case c.Rollouts < 1:
		return c, errors.New("ars: Rollouts must be positive; 1 is the default, see docs/ars.md for when more helps")
	case c.CheckpointEvery < 0:
		return c, errors.New("ars: CheckpointEvery must not be negative; zero takes no checkpoints")
	case c.CheckpointEvery > 0 && c.OnCheckpoint == nil:
		return c, errors.New("ars: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	return c, nil
}

// newPolicy returns the policy network with tanh hidden layers and a linear output.
func newPolicy(inputs, outputs int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs: inputs, Hidden: hidden, Outputs: outputs,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rng,
	})
}

// params returns the weights and the biases of the network in one vector.
func params(n *nn.Network) []float64 {
	var out []float64
	for _, l := range n.Layers {
		out = append(out, l.Weights...)
		out = append(out, l.Biases...)
	}
	return out
}

// setParams writes the vector p, in the order of params, into the network.
func setParams(n *nn.Network, p []float64) {
	k := 0
	for _, l := range n.Layers {
		k += copy(l.Weights, p[k:])
		k += copy(l.Biases, p[k:])
	}
}

func std(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	mean := 0.0
	for _, x := range v {
		mean += x
	}
	mean /= float64(len(v))
	ss := 0.0
	for _, x := range v {
		ss += (x - mean) * (x - mean)
	}
	return math.Sqrt(ss / float64(len(v)))
}

// stats are running sums of the observations. Merges happen in a fixed order.
type stats struct {
	count float64
	sum   []float64
	sumSq []float64
}

func newStats(dim int) *stats {
	return &stats{sum: make([]float64, dim), sumSq: make([]float64, dim)}
}

func (s *stats) add(obs []float64) {
	s.count++
	for j, x := range obs {
		s.sum[j] += x
		s.sumSq[j] += x * x
	}
}

func (s *stats) merge(o *stats) {
	s.count += o.count
	for j := range s.sum {
		s.sum[j] += o.sum[j]
		s.sumSq[j] += o.sumSq[j]
	}
}

// meanStd returns the mean and the standard deviation of each dimension. With
// no observations the mean is zero and the deviation one, so the normalization
// is the identity.
func (s *stats) meanStd() ([]float64, []float64) {
	mean := make([]float64, len(s.sum))
	sd := make([]float64, len(s.sum))
	for j := range s.sum {
		if s.count == 0 {
			sd[j] = 1
			continue
		}
		mean[j] = s.sum[j] / s.count
		v := s.sumSq[j]/s.count - mean[j]*mean[j]
		sd[j] = math.Sqrt(math.Max(v, 0))
	}
	return mean, sd
}

// normalize returns (obs − mean)/(sd + ε) for every dimension.
func normalize(obs, mean, sd []float64) []float64 {
	out := make([]float64, len(obs))
	for j := range obs {
		out[j] = (obs[j] - mean[j]) / (sd[j] + 1e-8)
	}
	return out
}
