// Package td3 trains a deterministic policy for continuous actions with twin
// delayed deep deterministic policy gradients (TD3, Fujimoto et al., 2018):
// two critics whose smaller estimate forms the target, a policy that is updated
// less often than the critics, and target policy smoothing.
//
// Setting Config.DDPG turns the three additions off: one critic, a policy update
// at every step, no smoothing. That is deep deterministic policy gradients
// (Lillicrap et al., 2016), the same code and not a second implementation.
//
// A run is a pure function of its seed.
package td3

import (
	"context"
	"errors"
	"fmt"
	"github.com/breskos/gopher-reward/internal/must"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/infer"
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

// Config configures a run. TotalSteps is required; zero fields take the defaults
// given below.
type Config struct {
	// TotalSteps is the number of environment steps; required.
	TotalSteps int
	// Hidden holds the neurons of each hidden layer, ReLU. Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Tau moves the target networks towards the online networks after every
	// policy update. Default 0.005.
	Tau float64
	// LearningRate is the Adam step size of the policy and the critics. Default 1e-3.
	LearningRate float64
	// BufferSize is the number of transitions the replay buffer keeps. Default 100,000.
	BufferSize int
	// BatchSize is the number of transitions per update. Default 128.
	BatchSize int
	// Warmup is the number of steps with uniformly random actions before the
	// policy acts and learns. Default 1000.
	Warmup int
	// ExplorationNoise is the standard deviation of the Gaussian noise added to
	// the actions while training, as a share of the half-width of each action
	// range. Default 0.1.
	ExplorationNoise float64
	// PolicyNoise is the standard deviation of the smoothing noise on the target
	// actions, as a share of the half-width. Default 0.2. Negative disables it.
	PolicyNoise float64
	// NoiseClip bounds the smoothing noise, as a share of the half-width. Default 0.5.
	NoiseClip float64
	// PolicyDelay is the number of critic updates per policy and target update.
	// Default 2.
	PolicyDelay int
	// DDPG selects deep deterministic policy gradients: one critic, a policy
	// update at every step and no target smoothing. It overrides the fields above.
	DDPG bool
	// MaxGradNorm clips the gradient norm of every update. Default 10.
	MaxGradNorm float64
	// BehaviourWeight is the weight of the imitation term in the policy loss of
	// TrainOffline: the policy is pulled towards the logged actions as well as up
	// the critic, which is TD3+BC (Fujimoto and Gu, 2021). The critic term is
	// scaled by its mean magnitude, so the weight is comparable across tasks; 2.5
	// is the value of the paper. Zero disables it. Used by TrainOffline only.
	BehaviourWeight float64
	// ConservativeWeight is the weight α of the conservative penalty of the critics
	// in TrainOffline: α·(log Σ exp Q(s,a) over sampled actions − Q(s, logged a))
	// pushes down the values of actions the log does not show (CQL, Kumar et al.,
	// 2020). Zero disables it. Used by TrainOffline only.
	ConservativeWeight float64
	// ConservativeSamples is the number of uniform and of policy actions sampled
	// per state for the conservative penalty. Default 4.
	ConservativeSamples int
	// Seed drives the environment, the exploration, the initialization and the
	// sampling of the replay buffer.
	Seed uint64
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
	// Progress, when not nil, is called after every finished training
	// episode. It runs on the training goroutine; a slow callback slows the
	// run. TrainOffline plays no episodes and does not call it.
	Progress func(Episode)
}

// Result is the outcome of a run.
type Result struct {
	// Actor is the policy network. Its outputs are the actions before the squashing;
	// use Deterministic to act with it.
	Actor *nn.Network
	// Center and Scale map the squashed action to the action box.
	Center, Scale []float64
	// Returns holds the return of every finished episode, in order.
	Returns []float64
	// Steps is the number of environment steps taken.
	Steps int
	// Updates is the number of critic updates made.
	Updates int
}

// Policy returns the policy to deploy, in the form eval.Run takes: the
// trained actor, without noise.
func (r *Result) Policy() eval.Policy {
	return func(obs []float64) []float64 {
		y, err := r.Actor.Predict(obs)
		if err != nil {
			return make([]float64, len(r.Scale))
		}
		return squash(y, r.Center, r.Scale)
	}
}

// Train learns the policy on e. The action space must be a Box.
func Train(ctx context.Context, e env.Env, cfg Config) (*Result, error) {
	if e == nil {
		return nil, errors.New("td3: Train needs an environment; pass the environment to learn in")
	}
	return run(ctx, e, cfg, nil)
}

// Resume continues a run from a checkpoint taken by an earlier run with the same
// environment and configuration. The networks, the optimizers, the replay log,
// the random sources and the counters are restored, so the continued run makes
// the same steps and updates an uninterrupted run would make, provided the
// environment has a snapshot (see [Checkpoint.HasEnvState]). Without one the
// episode in progress is replaced by a new one.
func Resume(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	if from == nil {
		return nil, errors.New("td3: Resume needs a checkpoint; use Train to start a run without one")
	}
	return run(ctx, e, cfg, from)
}

func run(ctx context.Context, e env.Env, cfg Config, from *Checkpoint) (*Result, error) {
	box, ok := e.ActionSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("td3: the action space must be a Box, got %T; use dqn for discrete actions", e.ActionSpace())
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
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

	var (
		obs        []float64
		u          *updater
		buffer     *transition.Log
		res        *Result
		episode    float64
		episodeLog []transition.Transition // kept only for Config.Relabel
		lastCP     = -1                    // the step of the last checkpoint, so a resume does not write it again
	)
	if from == nil {
		obs, err = e.Reset(envRng)
		if err != nil {
			return nil, fmt.Errorf("td3: reset: %w", err)
		}
		u, err = newUpdater(cfg, box, len(obs), netRng, exploreRng)
		if err != nil {
			return nil, err
		}
		buffer, err = transition.NewLog(cfg.BufferSize)
		if err != nil {
			return nil, err
		}
		res = &Result{Actor: u.actor, Center: u.center, Scale: u.scale}
	} else {
		rs, err := from.restore(e, cfg, box, runState{
			envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc,
			netRng: netRng, exploreRng: exploreRng, e: e,
		})
		if err != nil {
			return nil, err
		}
		obs, u, buffer, res = rs.obs, rs.u, rs.buffer, rs.res
		episode, episodeLog = rs.episode, rs.episodeLog
		lastCP = from.Steps
		if obs == nil { // no environment snapshot: the episode in progress starts again
			obs, err = e.Reset(envRng)
			if err != nil {
				return nil, fmt.Errorf("td3: reset: %w", err)
			}
			episode, episodeLog = 0, nil
		}
	}
	dim := len(u.scale)
	low, high := u.low, u.high

	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		if cfg.CheckpointEvery > 0 && res.Steps > 0 && res.Steps != lastCP && res.Steps%cfg.CheckpointEvery == 0 {
			cp, err := (runState{
				obs: obs, u: u, buffer: buffer, res: res, episode: episode, episodeLog: episodeLog,
				envSrc: envSrc, netSrc: netSrc, exploreSrc: exploreSrc, batchSrc: batchSrc,
				netRng: netRng, exploreRng: exploreRng, e: e,
			}).checkpoint()
			if err != nil {
				return res, err
			}
			if err := cfg.OnCheckpoint(cp); err != nil {
				return res, fmt.Errorf("td3: checkpoint: %w", err)
			}
			lastCP = res.Steps
		}
		var action []float64
		if res.Steps < cfg.Warmup {
			action = make([]float64, dim)
			for j := range dim {
				action[j] = low[j] + u.rng.Float64()*(high[j]-low[j])
			}
		} else {
			action = u.explore(obs)
		}

		st, err := e.Step(action)
		if err != nil {
			return res, fmt.Errorf("td3: step: %w", err)
		}
		res.Steps++
		episode += st.Reward
		// Done means termination only: a truncated episode is bootstrapped from
		// its last observation.
		tr := transition.Transition{
			State: obs, Action: action, Reward: st.Reward,
			NextState: st.Observation, Done: st.Terminated, Probability: 1,
		}
		if err := buffer.Append(tr); err != nil {
			return res, fmt.Errorf("td3: transition: %w", err)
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
			if cfg.Relabel != nil {
				for _, extra := range cfg.Relabel(episodeLog) {
					if err := buffer.Append(extra); err != nil {
						return res, fmt.Errorf("td3: relabelled transition: %w", err)
					}
				}
				episodeLog = episodeLog[:0]
			}
			obs, err = e.Reset(envRng)
			if err != nil {
				return res, fmt.Errorf("td3: reset: %w", err)
			}
		} else {
			obs = st.Observation
		}

		if res.Steps < cfg.Warmup || buffer.Len() < cfg.BatchSize {
			continue
		}
		batch, err := buffer.SampleInto(batchRng, batchBuf, cfg.BatchSize)
		if err != nil {
			return res, fmt.Errorf("td3: sample: %w", err)
		}
		batchBuf = batch
		if err := u.update(batch); err != nil {
			return res, err
		}
		res.Updates++
	}
	return res, nil
}

// TrainOffline learns from a fixed log of transitions, without an environment, for
// cfg.TotalSteps gradient steps. With BehaviourWeight it is TD3+BC; with
// ConservativeWeight it adds the conservative penalty of CQL to the critics. The
// log's actions must lie in the box. The policy is returned as Result.Actor, with
// Policy for acting.
func TrainOffline(ctx context.Context, data []transition.Transition, box space.Box, cfg Config) (*Result, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if len(data) == 0 {
		return nil, errors.New("td3: the log is empty")
	}
	d := len(data[0].State)
	dim := box.Dim()
	netRng := rand.New(rand.NewPCG(cfg.Seed, 22))
	exploreRng := rand.New(rand.NewPCG(cfg.Seed, 33))
	for i, t := range data {
		if len(t.State) != d || len(t.NextState) != d || len(t.Action) != dim {
			return nil, fmt.Errorf("td3: transition %d does not match the state and action sizes %d and %d", i, d, dim)
		}
	}
	u, err := newUpdater(cfg, box, d, netRng, exploreRng)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, 44))
	res := &Result{Actor: u.actor, Center: u.center, Scale: u.scale}
	for range cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		idx := make([]transition.Transition, cfg.BatchSize)
		for k := range idx {
			idx[k] = data[rng.IntN(len(data))]
		}
		if err := u.update(idx); err != nil {
			return res, err
		}
		res.Updates++
	}
	res.Steps = 0
	return res, nil
}

// newUpdater builds the networks of a run for the states of length d and the box.
// The random sources netRng and exploreRng are the ones the networks are built
// with and the exploration draws from; a checkpoint saves them.
func newUpdater(cfg Config, box space.Box, d int, netRng, exploreRng *rand.Rand) (*updater, error) {
	dim := box.Dim()
	low, high := box.Low(), box.High()
	center := make([]float64, dim)
	scale := make([]float64, dim)
	for j := range dim {
		center[j] = (low[j] + high[j]) / 2
		scale[j] = (high[j] - low[j]) / 2
		if !(scale[j] > 0) {
			return nil, fmt.Errorf("td3: action dimension %d has an empty range", j)
		}
	}
	actor, err := nn.New(nn.Config{
		Inputs: d, Hidden: cfg.Hidden, Outputs: dim,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
	})
	if err != nil {
		return nil, fmt.Errorf("td3: actor: %w", err)
	}
	critics := make([]*nn.Network, cfg.critics())
	for i := range critics {
		critics[i], err = nn.New(nn.Config{
			Inputs: d + dim, Hidden: cfg.Hidden, Outputs: 1,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng,
		})
		if err != nil {
			return nil, fmt.Errorf("td3: critic: %w", err)
		}
	}
	targetCritics := make([]*nn.Network, len(critics))
	for i, c := range critics {
		targetCritics[i] = c.Clone()
	}
	criticSteps := make([]nn.Step, len(critics))
	for i := range criticSteps {
		criticSteps[i] = stepOf(cfg, netRng)
	}
	return &updater{
		pred:  infer.NewCache(),
		actor: actor, critics: critics, targetActor: actor.Clone(), targetCritics: targetCritics,
		criticSteps: criticSteps, actorStep: stepOf(cfg, netRng),
		center: center, scale: scale, low: low, high: high,
		cfg: cfg, rng: exploreRng,
	}, nil
}

// updater holds the networks and the settings of the updates.
type updater struct {
	pred               *infer.Cache // single-observation predictions, without allocating
	actor, targetActor *nn.Network
	critics            []*nn.Network
	targetCritics      []*nn.Network
	criticSteps        []nn.Step
	actorStep          nn.Step
	center, scale      []float64
	low, high          []float64
	cfg                Config
	rng                *rand.Rand
	updates            int
}

// explore returns the action for obs with exploration noise, clipped to the box.
func (u *updater) explore(obs []float64) []float64 {
	y, err := u.pred.Predict(u.actor, obs) // the observation has the size of the network's input
	must.OK(err)
	a := squash(y, u.center, u.scale)
	for j := range a {
		a[j] += u.cfg.ExplorationNoise * u.scale[j] * u.rng.NormFloat64()
		a[j] = clamp(a[j], u.low[j], u.high[j])
	}
	return a
}

// update makes one critic step on a batch and, every PolicyDelay updates, one
// policy step and one target step.
func (u *updater) update(batch []transition.Transition) error {
	n := len(batch)
	dim := len(u.scale)

	// Targets: the reward plus the discounted smaller of the target critics at the
	// smoothed target action of the next state.
	ys := make([]float64, n)
	x := make([]float64, len(batch[0].NextState)+dim) // scratch: next state and action
	for i, t := range batch {
		ys[i] = t.Reward
		if t.Done {
			continue
		}
		a := u.smoothedTargetAction(t.NextState)
		copy(x, t.NextState)
		copy(x[len(t.NextState):], a)
		best := math.Inf(1)
		for _, c := range u.targetCritics {
			q, err := u.pred.Predict(c, x)
			must.OK(err)
			best = math.Min(best, q[0])
		}
		ys[i] += u.cfg.Gamma * best
	}

	xs := make([][]float64, n)
	width := len(batch[0].State) + len(batch[0].Action)
	xsFlat := make([]float64, n*width)
	for i, t := range batch {
		xs[i] = xsFlat[i*width : (i+1)*width]
		copy(xs[i], t.State)
		copy(xs[i][len(t.State):], t.Action)
	}
	if u.cfg.ConservativeWeight > 0 {
		if err := u.conservativeCriticStep(batch, xs, ys); err != nil {
			return err
		}
	} else {
		for k, c := range u.critics {
			grad := func(i int, y, dz []float64) float64 {
				e := y[0] - ys[i]
				dz[0] = e
				return 0.5 * e * e
			}
			if _, err := c.TrainBatchGradient(xs, grad, u.criticSteps[k]); err != nil {
				return fmt.Errorf("td3: critic: %w", err)
			}
		}
	}
	u.updates++
	if u.updates%u.cfg.PolicyDelay != 0 {
		return nil
	}

	// Policy: ascend the first critic along the gradient with respect to the action.
	// With BehaviourWeight the loss is −λ·Q(s, π(s)) + BehaviourWeight·(π(s) − a)²,
	// where λ = 1 / mean |Q| over the batch (TD3+BC).
	states := make([][]float64, n)
	acts := make([][]float64, n)
	for i, t := range batch {
		states[i] = t.State
		y, err := u.pred.Predict(u.actor, t.State)
		must.OK(err)
		acts[i] = squash(y, u.center, u.scale)
	}
	dqda, err := actionGradients(u.critics[0], states, acts, dim)
	if err != nil {
		return err
	}
	lambda := 1.0
	if u.cfg.BehaviourWeight > 0 {
		var mag float64
		for i := range batch {
			q, err := u.pred.Predict(u.critics[0], concat(states[i], acts[i]))
			must.OK(err)
			mag += math.Abs(q[0])
		}
		lambda = u.cfg.BehaviourWeight / math.Max(mag/float64(n), 1e-8)
	}
	actorGrad := func(i int, y, dz []float64) float64 {
		// da/dy = scale·(1 − tanh²(y)); the loss gradient with respect to the action is
		// −λ·dQ/da, plus the imitation term 2·(a − logged a) when BehaviourWeight is set.
		for j := range dz {
			t := math.Tanh(y[j])
			ga := -lambda * dqda[i][j]
			if u.cfg.BehaviourWeight > 0 {
				a := u.center[j] + u.scale[j]*t
				ga += 2 * u.cfg.BehaviourWeight * (a - batch[i].Action[j])
			}
			dz[j] = ga * u.scale[j] * (1 - t*t)
		}
		return 0
	}
	if _, err := u.actor.TrainBatchGradient(states, actorGrad, u.actorStep); err != nil {
		return fmt.Errorf("td3: actor: %w", err)
	}
	must.OK(u.targetActor.Blend(u.actor, u.cfg.Tau))
	for i, c := range u.critics {
		must.OK(u.targetCritics[i].Blend(c, u.cfg.Tau))
	}
	return nil
}

// conservativeCriticStep updates the critics with the conservative penalty. For
// every state it samples ConservativeSamples uniform actions and as many policy
// actions; the penalty α·(log Σ exp Q over the samples − Q of the logged action)
// gives the logged action the gradient −α and the samples the softmax weights
// times α. The rows of the batch and of the samples go through one update.
func (u *updater) conservativeCriticStep(batch []transition.Transition, xs [][]float64, ys []float64) error {
	n := len(batch)
	dim := len(u.scale)
	k := u.cfg.ConservativeSamples
	m := 2 * k
	alpha := u.cfg.ConservativeWeight

	rows := make([][]float64, 0, n+n*m)
	rows = append(rows, xs...)
	for _, t := range batch {
		for range k {
			a := make([]float64, dim)
			for j := range dim {
				a[j] = u.low[j] + u.rng.Float64()*(u.high[j]-u.low[j])
			}
			rows = append(rows, concat(t.State, a))
		}
		y, err := u.pred.Predict(u.actor, t.State)
		must.OK(err)
		pa := squash(y, u.center, u.scale)
		for range k {
			rows = append(rows, concat(t.State, pa))
		}
	}

	for ci, c := range u.critics {
		q := make([]float64, len(rows))
		for r := range rows {
			out, err := u.pred.Predict(c, rows[r])
			must.OK(err)
			q[r] = out[0]
		}
		weights := make([]float64, n*m)
		for i := range batch {
			sampled := q[n+i*m : n+(i+1)*m]
			maxQ := math.Inf(-1)
			for _, v := range sampled {
				maxQ = math.Max(maxQ, v)
			}
			var sum float64
			for j, v := range sampled {
				weights[i*m+j] = math.Exp(v - maxQ)
				sum += weights[i*m+j]
			}
			for j := range sampled {
				weights[i*m+j] /= sum
			}
		}
		grad := func(r int, y, dz []float64) float64 {
			if r < n {
				e := y[0] - ys[r]
				dz[0] = e - alpha
				return 0.5 * e * e
			}
			dz[0] = alpha * weights[r-n]
			return 0
		}
		if _, err := c.TrainBatchGradient(rows, grad, u.criticSteps[ci]); err != nil {
			return fmt.Errorf("td3: critic: %w", err)
		}
	}
	return nil
}

// smoothedTargetAction returns the target policy's action in the next state with
// clipped Gaussian noise, clipped to the box.
func (u *updater) smoothedTargetAction(next []float64) []float64 {
	y, err := u.pred.Predict(u.targetActor, next)
	must.OK(err)
	a := squash(y, u.center, u.scale)
	if u.cfg.PolicyNoise <= 0 {
		return a
	}
	for j := range a {
		noise := u.cfg.PolicyNoise * u.scale[j] * u.rng.NormFloat64()
		lim := u.cfg.NoiseClip * u.scale[j]
		noise = clamp(noise, -lim, lim)
		a[j] = clamp(a[j]+noise, u.low[j], u.high[j])
	}
	return a
}

// actionGradients returns, for every sample, the gradient of the critic's output
// with respect to the action.
func actionGradients(c *nn.Network, states, acts [][]float64, dim int) ([][]float64, error) {
	xs := make([][]float64, len(states))
	for i := range states {
		xs[i] = concat(states[i], acts[i])
	}
	grads, _, err := c.InputGradients(xs, func(_ int, _, dz []float64) float64 {
		dz[0] = 1
		return 0
	})
	if err != nil {
		return nil, fmt.Errorf("td3: input gradients: %w", err)
	}
	out := make([][]float64, len(grads))
	for i, g := range grads {
		out[i] = g[len(g)-dim:]
	}
	return out, nil
}

// squash maps the actor's outputs to the action box with tanh.
func squash(y, center, scale []float64) []float64 {
	a := make([]float64, len(y))
	for j := range y {
		a[j] = center[j] + scale[j]*math.Tanh(y[j])
	}
	return a
}

func stepOf(cfg Config, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}
}

func clamp(v, lo, hi float64) float64 {
	return math.Max(lo, math.Min(hi, v))
}

func concat(a, b []float64) []float64 {
	out := make([]float64, 0, len(a)+len(b))
	out = append(out, a...)
	return append(out, b...)
}

// critics returns the number of critics.
func (c Config) critics() int {
	if c.DDPG {
		return 1
	}
	return 2
}

func (c Config) withDefaults() (Config, error) {
	if c.TotalSteps <= 0 {
		return c, errors.New("td3: TotalSteps must be positive; set it to the number of environment steps to train for")
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	if c.CheckpointEvery < 0 {
		return c, errors.New("td3: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if c.CheckpointEvery > 0 && c.OnCheckpoint == nil {
		return c, errors.New("td3: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, errors.New("td3: Gamma must be in (0, 1], the discount factor; 0.99 is the usual choice")
	}
	if c.Tau == 0 {
		c.Tau = 0.005
	}
	if !(c.Tau > 0 && c.Tau <= 1) {
		return c, errors.New("td3: Tau must be in (0, 1], the soft-update rate of the target networks; 0.005 is the default")
	}
	if c.LearningRate == 0 {
		c.LearningRate = 1e-3
	}
	if !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0) {
		return c, errors.New("td3: LearningRate must be positive and finite; 1e-3 is the default")
	}
	if c.BufferSize == 0 {
		c.BufferSize = 100_000
	}
	if c.BatchSize == 0 {
		c.BatchSize = 128
	}
	if c.BatchSize < 1 || c.BufferSize < c.BatchSize {
		return c, errors.New("td3: BufferSize must be at least BatchSize, and BatchSize positive; raise BufferSize or lower BatchSize")
	}
	if c.Warmup == 0 {
		c.Warmup = 1000
	}
	if c.ExplorationNoise == 0 {
		c.ExplorationNoise = 0.1
	}
	if c.ExplorationNoise < 0 {
		return c, errors.New("td3: ExplorationNoise must not be negative; 0.1 is the default, 0 turns the noise off")
	}
	if c.PolicyNoise == 0 {
		c.PolicyNoise = 0.2
	}
	if c.NoiseClip == 0 {
		c.NoiseClip = 0.5
	}
	if c.PolicyDelay == 0 {
		c.PolicyDelay = 2
	}
	if c.DDPG {
		c.PolicyDelay = 1
		c.PolicyNoise = -1
	}
	if c.PolicyDelay < 1 {
		return c, errors.New("td3: PolicyDelay must be at least 1; 2 is the paper's value, 1 updates the policy at every step")
	}
	if c.MaxGradNorm == 0 {
		c.MaxGradNorm = 10
	}
	if c.BehaviourWeight < 0 || c.ConservativeWeight < 0 {
		return c, errors.New("td3: BehaviourWeight and ConservativeWeight must not be negative; 0 turns each off")
	}
	if c.ConservativeSamples == 0 {
		c.ConservativeSamples = 4
	}
	if c.ConservativeSamples < 1 {
		return c, errors.New("td3: ConservativeSamples must be positive; 4 is the default")
	}
	return c, nil
}
