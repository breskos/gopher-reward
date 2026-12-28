package sac

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/lagrange"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/transition"
)

// checkpointVersion is the version of the checkpoint format.
const checkpointVersion = 1

// Checkpoint is the state of a soft actor-critic run between two environment
// steps: the actor, the critics and their targets, the optimizer states, the
// temperature and its optimizer, the replay log, the random sources, the counters,
// and the state of the environment when it has a snapshot. Resume continues the
// run from it. Both the two-critic and the ensemble form are covered (quantile
// critics and CrossQ, see Config).
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it.
type Checkpoint struct {
	Version       int                     `json:"version"`
	Steps         int                     `json:"steps"`
	Updates       int                     `json:"updates"`
	Obs           []float64               `json:"obs,omitempty"`
	Episode       float64                 `json:"episode"`
	Returns       []float64               `json:"returns,omitempty"`
	EpisodeLog    []transition.Transition `json:"episode_log,omitempty"`
	Buffer        transition.LogState     `json:"buffer"`
	Ensemble      bool                    `json:"ensemble"`
	Actor         []byte                  `json:"actor"`
	ActorOpt      []byte                  `json:"actor_optimizer"`
	Critics       [][]byte                `json:"critics"`
	Targets       [][]byte                `json:"targets,omitempty"` // empty entries: no target (CrossQ)
	CriticOpts    [][]byte                `json:"critic_optimizers"`
	LogAlpha      float64                 `json:"log_alpha"`
	AlphaMoment   float64                 `json:"alpha_moment"`
	AlphaVariance float64                 `json:"alpha_variance"`
	AlphaStep     int                     `json:"alpha_step"`
	WarmPrev      []float64               `json:"warm_previous"`
	EnvRng        []byte                  `json:"env_rng"`
	NetRng        []byte                  `json:"net_rng"`
	ExploreRng    []byte                  `json:"explore_rng"`
	BatchRng      []byte                  `json:"batch_rng"`
	Env           []byte                  `json:"env,omitempty"`
	// The constraint state, present when the run has a Constraint.
	CostCritic []byte  `json:"cost_critic,omitempty"`
	CostTarget []byte  `json:"cost_target,omitempty"`
	CostOpt    []byte  `json:"cost_optimizer,omitempty"`
	Lambda     float64 `json:"lambda,omitempty"`
	// Dual is the state of the multiplier's controller. A checkpoint without it
	// resumes with Lambda as the integral term.
	Dual        *lagrange.State `json:"dual,omitempty"`
	EpisodeCost float64         `json:"episode_cost,omitempty"`
	Costs       []float64       `json:"costs,omitempty"`
	// ExtraCosts holds the state of the constraints after the first, with
	// Config.Constraints.
	ExtraCosts []ExtraCostState `json:"extra_costs,omitempty"`
}

// ExtraCostState is the stored state of a constraint after the first: its cost
// critic, target and optimizer, the multiplier and its controller, the cost of
// the episode in progress and of the finished ones.
type ExtraCostState struct {
	CostCritic  []byte         `json:"cost_critic"`
	CostTarget  []byte         `json:"cost_target"`
	CostOpt     []byte         `json:"cost_optimizer"`
	Lambda      float64        `json:"lambda"`
	Dual        lagrange.State `json:"dual"`
	EpisodeCost float64        `json:"episode_cost"`
	Costs       []float64      `json:"costs,omitempty"`
}

// HasEnvState reports whether the checkpoint holds the state of the environment.
func (c *Checkpoint) HasEnvState() bool { return c.Env != nil }

// Write stores the checkpoint as JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadCheckpoint reads a checkpoint written by Write, checking the version and the
// fields that can be checked before the run; the networks are checked when the
// run resumes.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var c Checkpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("sac: checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("sac: checkpoint version %d is not supported; this library reads version %d", c.Version, checkpointVersion)
	}
	if c.Steps < 0 || c.Updates < 0 {
		return nil, fmt.Errorf("sac: checkpoint has %d steps and %d updates; both must be zero or more", c.Steps, c.Updates)
	}
	if len(c.Obs) == 0 {
		return nil, errors.New("sac: checkpoint has no observation")
	}
	if len(c.Actor) == 0 || len(c.ActorOpt) == 0 {
		return nil, errors.New("sac: checkpoint has no actor or actor optimizer")
	}
	if len(c.Critics) == 0 || len(c.CriticOpts) != len(c.Critics) {
		return nil, fmt.Errorf("sac: checkpoint has %d critics and %d optimizers", len(c.Critics), len(c.CriticOpts))
	}
	if len(c.Targets) != 0 && len(c.Targets) != len(c.Critics) {
		return nil, fmt.Errorf("sac: checkpoint has %d targets for %d critics", len(c.Targets), len(c.Critics))
	}
	if c.AlphaVariance < 0 || c.AlphaStep < 0 {
		return nil, errors.New("sac: checkpoint temperature optimizer state is not valid")
	}
	return &c, nil
}

// netBytes stores a network in the gopher-learn format. Writing to a buffer
// cannot fail, and the networks of a run are always storable.
func netBytes(n *nn.Network) []byte {
	var buf bytes.Buffer
	must.OK(persist.WriteNetwork(&buf, n))
	return buf.Bytes()
}

// readNet reads a stored network; what names it in the error.
func readNet(b []byte, what string) (*nn.Network, error) {
	n, err := persist.ReadNetwork(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("sac: checkpoint %s: %w", what, err)
	}
	return n, nil
}

// optBytes stores an optimizer; every optimizer of a run can be stored.
func optBytes(s nn.Step) []byte {
	b, err := nn.MarshalOptimizer(s.Optimizer)
	must.OK(err)
	return b
}

// readOpt reads a stored optimizer; what names it in the error.
// checkShape refuses a stored network whose sizes differ from the config's.
func checkShape(n *nn.Network, in, out int, what string) error {
	if n.InputSize() != in || n.OutputSize() != out {
		return fmt.Errorf("sac: checkpoint %s takes %d values and gives %d, the config needs %d and %d",
			what, n.InputSize(), n.OutputSize(), in, out)
	}
	return nil
}

// readOpt reads a stored optimizer; what names it in the error.
func readOpt(b []byte, what string) (nn.Optimizer, error) {
	o, err := nn.UnmarshalOptimizer(b)
	if err != nil {
		return nil, fmt.Errorf("sac: checkpoint %s optimizer: %w", what, err)
	}
	return o, nil
}

// runState is what a run holds between steps; a checkpoint saves it.
type runState struct {
	obs        []float64
	actor      *nn.Network
	ens        *ensemble
	c1, c2     *nn.Network
	t1, t2     *nn.Network
	step1      nn.Step
	step2      nn.Step
	actorStep  nn.Step
	logAlpha   float64
	alphaOpt   scalarAdam
	buffer     *transition.Log
	warmPrev   []float64
	res        *Result
	episode    float64
	episodeLog []transition.Transition
	envSrc     *rand.PCG
	netSrc     *rand.PCG
	exploreSrc *rand.PCG
	batchSrc   *rand.PCG
	netRng     *rand.Rand
	exploreRng *rand.Rand
	pred       *infer.Cache
	center     []float64
	scale      []float64
	cq, tq     *nn.Network // cost critic and target, with a Constraint
	cqStep     nn.Step
	lambda     float64
	dual       lagrange.State
	epCost     float64
	extra      []*extraCost
	e          env.Env
}

// checkpoint copies the run state into a Checkpoint.
func (s runState) checkpoint() (*Checkpoint, error) {
	c := &Checkpoint{
		Steps: s.res.Steps, Updates: s.res.Updates,
		Obs:     slices.Clone(s.obs),
		Episode: s.episode, Returns: slices.Clone(s.res.Returns),
		EpisodeLog:  slices.Clone(s.episodeLog),
		Buffer:      s.buffer.State(),
		Ensemble:    s.ens != nil,
		LogAlpha:    s.logAlpha,
		AlphaMoment: s.alphaOpt.m, AlphaVariance: s.alphaOpt.v, AlphaStep: s.alphaOpt.t,
		WarmPrev: slices.Clone(s.warmPrev),
	}
	var err error
	actor := s.actor
	if s.ens != nil {
		actor = s.ens.actor
	}
	c.Actor = netBytes(actor)
	actorStep := s.actorStep
	if s.ens != nil {
		actorStep = s.ens.actorStep
	}
	c.ActorOpt = optBytes(actorStep)
	critics, targets, steps := []*nn.Network{s.c1, s.c2}, []*nn.Network{s.t1, s.t2}, []nn.Step{s.step1, s.step2}
	if s.ens != nil {
		critics, targets, steps = s.ens.critics, s.ens.targets, s.ens.steps
	}
	for i, cr := range critics {
		c.Critics = append(c.Critics, netBytes(cr))
		c.CriticOpts = append(c.CriticOpts, optBytes(steps[i]))
	}
	for _, t := range targets {
		if t == nil {
			c.Targets = append(c.Targets, nil)
			continue
		}
		c.Targets = append(c.Targets, netBytes(t))
	}
	if !anyTarget(c.Targets) {
		c.Targets = nil
	}
	// A PCG always marshals.
	c.EnvRng, _ = s.envSrc.MarshalBinary()
	c.NetRng, _ = s.netSrc.MarshalBinary()
	c.ExploreRng, _ = s.exploreSrc.MarshalBinary()
	c.BatchRng, _ = s.batchSrc.MarshalBinary()
	if s.cq != nil {
		c.CostCritic = netBytes(s.cq)
		c.CostTarget = netBytes(s.tq)
		c.CostOpt = optBytes(s.cqStep)
		c.Lambda, c.EpisodeCost = s.lambda, s.epCost
		dual := s.dual
		c.Dual = &dual
		c.Costs = slices.Clone(s.res.Costs)
		for _, x := range s.extra {
			c.ExtraCosts = append(c.ExtraCosts, ExtraCostState{
				CostCritic: netBytes(x.cq), CostTarget: netBytes(x.tq), CostOpt: optBytes(x.step),
				Lambda: x.lambda, Dual: x.dual, EpisodeCost: x.epCost, Costs: slices.Clone(x.costs),
			})
		}
	}
	c.Env, err = env.SnapshotOf(s.e)
	if errors.Is(err, errors.ErrUnsupported) {
		c.Env, err = nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("sac: checkpoint environment: %w", err)
	}
	return c, nil
}

func anyTarget(ts [][]byte) bool {
	for _, t := range ts {
		if t != nil {
			return true
		}
	}
	return false
}

// restore rebuilds the run state of c for cfg. The random sources are set in
// place; the networks and optimizers are the stored ones.
func (c *Checkpoint) restore(e env.Env, cfg Config, dim int, s runState) (runState, error) {
	for _, src := range []struct {
		s    *rand.PCG
		b    []byte
		what string
	}{{s.envSrc, c.EnvRng, "environment"}, {s.netSrc, c.NetRng, "network"},
		{s.exploreSrc, c.ExploreRng, "exploration"}, {s.batchSrc, c.BatchRng, "batch"}} {
		if err := src.s.UnmarshalBinary(src.b); err != nil {
			return runState{}, fmt.Errorf("sac: checkpoint %s random source: %w", src.what, err)
		}
	}
	if d := e.ObservationSpace().Dim(); len(c.Obs) != d {
		return runState{}, fmt.Errorf("sac: checkpoint observation has %d elements, the environment has %d", len(c.Obs), d)
	}
	if len(c.WarmPrev) != dim {
		return runState{}, fmt.Errorf("sac: checkpoint warm-up state has %d elements, the action space has %d", len(c.WarmPrev), dim)
	}
	if c.Ensemble != cfg.ensembleOn() {
		return runState{}, errors.New("sac: checkpoint and config disagree on the critics (quantiles, CrossQ or REDQ); resume with the config the run was started with")
	}
	od := e.ObservationSpace().Dim()
	actor, err := readNet(c.Actor, "actor")
	if err != nil {
		return runState{}, err
	}
	if err := checkShape(actor, od, 2*dim, "actor"); err != nil {
		return runState{}, err
	}
	// Critics take the observation and the action and give one value, or one
	// per quantile in the quantile form.
	outs := 1
	if cfg.ensembleOn() {
		outs = max(cfg.Quantiles, 1)
	}
	actorOpt, err := readOpt(c.ActorOpt, "actor")
	if err != nil {
		return runState{}, err
	}
	out := runState{
		actor: actor, logAlpha: c.LogAlpha,
		alphaOpt: scalarAdam{m: c.AlphaMoment, v: c.AlphaVariance, t: c.AlphaStep},
		warmPrev: slices.Clone(c.WarmPrev), episode: c.Episode,
		episodeLog: slices.Clone(c.EpisodeLog),
		res:        &Result{Actor: actor, Steps: c.Steps, Updates: c.Updates, Returns: slices.Clone(c.Returns)},
		envSrc:     s.envSrc, netSrc: s.netSrc, exploreSrc: s.exploreSrc, batchSrc: s.batchSrc,
		netRng: s.netRng, exploreRng: s.exploreRng, e: e,
	}
	if c.Env != nil {
		if err := env.RestoreOf(e, c.Env); err != nil {
			return runState{}, fmt.Errorf("sac: checkpoint environment: %w", err)
		}
		out.obs = slices.Clone(c.Obs)
	} // else obs stays nil: the run starts a new episode
	if cfg.Constraint == nil && c.CostCritic != nil {
		return runState{}, errors.New("sac: checkpoint has a cost critic but the config has no Constraint")
	}
	if cfg.Constraint != nil {
		if c.CostCritic == nil {
			return runState{}, errors.New("sac: checkpoint has no cost critic but the config has a Constraint")
		}
		if out.cq, err = readNet(c.CostCritic, "cost critic"); err != nil {
			return runState{}, err
		}
		if err := checkShape(out.cq, od+dim, 1, "cost critic"); err != nil {
			return runState{}, err
		}
		if out.tq, err = readNet(c.CostTarget, "cost target"); err != nil {
			return runState{}, err
		}
		if err := checkShape(out.tq, od+dim, 1, "cost target"); err != nil {
			return runState{}, err
		}
		o, err := readOpt(c.CostOpt, "cost critic")
		if err != nil {
			return runState{}, err
		}
		out.cqStep = nn.Step{Optimizer: o, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: s.netRng}
		out.dual = lagrange.FromLambda(c.Lambda)
		if c.Dual != nil {
			out.dual = *c.Dual
		}
		if err := out.dual.Check("sac: checkpoint"); err != nil {
			return runState{}, err
		}
		if out.dual.Lambda != c.Lambda {
			return runState{}, fmt.Errorf("sac: checkpoint multiplier %v differs from its controller state %v", c.Lambda, out.dual.Lambda)
		}
		if math.IsNaN(c.EpisodeCost) || math.IsInf(c.EpisodeCost, 0) || c.EpisodeCost < 0 {
			return runState{}, fmt.Errorf("sac: checkpoint episode cost %v is not a finite cost", c.EpisodeCost)
		}
		out.lambda, out.epCost = c.Lambda, c.EpisodeCost
		out.res.Costs = slices.Clone(c.Costs)
		extras := cfg.extraConstraints()
		if len(c.ExtraCosts) != len(extras) {
			return runState{}, fmt.Errorf("sac: checkpoint holds %d constraints, the config has %d; resume with the constraints the run was started with", len(c.ExtraCosts)+1, len(extras)+1)
		}
		for k, xs := range c.ExtraCosts {
			x, err := restoreExtraCost(extras[k], xs, od+dim, cfg, s.netRng)
			if err != nil {
				return runState{}, err
			}
			out.extra = append(out.extra, x)
		}
		out.res.Lambdas = lambdasOf(cfg, out.lambda, out.extra)
		out.res.AllCosts = allCostsOf(out.res.Costs, out.extra)
	} else if len(c.ExtraCosts) > 0 {
		return runState{}, errors.New("sac: checkpoint has the state of several constraints but the config has none")
	}
	if out.buffer, err = transition.RestoreLog(c.Buffer); err != nil {
		return runState{}, fmt.Errorf("sac: checkpoint replay: %w", err)
	}
	if out.buffer.Capacity() != cfg.BufferSize {
		return runState{}, fmt.Errorf("sac: checkpoint replay holds %d transitions, the config %d", out.buffer.Capacity(), cfg.BufferSize)
	}
	actorStep := nn.Step{Optimizer: actorOpt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: s.netRng}
	critics, steps := make([]*nn.Network, len(c.Critics)), make([]nn.Step, len(c.Critics))
	for i := range c.Critics {
		if critics[i], err = readNet(c.Critics[i], "critic"); err != nil {
			return runState{}, err
		}
		if err := checkShape(critics[i], od+dim, outs, "critic"); err != nil {
			return runState{}, err
		}
		o, err := readOpt(c.CriticOpts[i], "critic")
		if err != nil {
			return runState{}, err
		}
		steps[i] = nn.Step{Optimizer: o, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: s.netRng}
	}
	targets := make([]*nn.Network, len(c.Critics))
	for i := range c.Targets {
		if c.Targets[i] != nil {
			if targets[i], err = readNet(c.Targets[i], "target"); err != nil {
				return runState{}, err
			}
			if err := checkShape(targets[i], od+dim, outs, "target"); err != nil {
				return runState{}, err
			}
		}
	}
	if cfg.ensembleOn() {
		ens := newEnsemble(cfg, s.pred, actor, e.ObservationSpace().Dim(), dim, s.center, s.scale,
			rand.New(rand.NewPCG(0, 0)), s.exploreRng)
		if len(critics) != len(ens.critics) {
			return runState{}, fmt.Errorf("sac: checkpoint has %d critics, the config builds %d", len(critics), len(ens.critics))
		}
		for k, c := range critics {
			if err := sameNormalization(c, ens.critics[k]); err != nil {
				return runState{}, fmt.Errorf("sac: critic %d: %w", k, err)
			}
		}
		ens.actorStep = actorStep
		ens.critics, ens.steps, ens.targets = critics, steps, targets
		if cfg.CrossQ {
			ens.targets = nil
		}
		out.ens = ens
		return out, nil
	}
	if len(critics) != 2 {
		return runState{}, fmt.Errorf("sac: checkpoint has %d critics, the two-critic form has 2", len(critics))
	}
	out.c1, out.c2 = critics[0], critics[1]
	out.t1, out.t2 = targets[0], targets[1]
	out.actorStep, out.step1, out.step2 = actorStep, steps[0], steps[1]
	return out, nil
}

// sameNormalization checks that a restored network normalizes as the one the
// config builds: layer normalization in the same layers, and batch
// normalization in the same layers with the same settings.
func sameNormalization(got, want *nn.Network) error {
	if len(got.Layers) != len(want.Layers) {
		return fmt.Errorf("%d layers, the config builds %d", len(got.Layers), len(want.Layers))
	}
	for i, l := range got.Layers {
		w := want.Layers[i]
		if l.Norm != w.Norm {
			return fmt.Errorf("layer %d: layer normalization %v, the config has %v; resume with the config the run was started with", i, l.Norm, w.Norm)
		}
		if (l.Batch == nil) != (w.Batch == nil) {
			return fmt.Errorf("layer %d: batch normalization %v, the config has %v; resume with the config the run was started with", i, l.Batch != nil, w.Batch != nil)
		}
		if l.Batch != nil && l.Batch.BatchNorm != w.Batch.BatchNorm {
			return fmt.Errorf("layer %d: batch normalization %+v, the config has %+v", i, l.Batch.BatchNorm, w.Batch.BatchNorm)
		}
	}
	return nil
}

// restoreExtraCost restores a constraint after the first.
func restoreExtraCost(con Constraint, xs ExtraCostState, inputs int, cfg Config, netRng *rand.Rand) (*extraCost, error) {
	x := &extraCost{cfg: con}
	var err error
	if x.cq, err = readNet(xs.CostCritic, "cost critic"); err != nil {
		return nil, err
	}
	if x.tq, err = readNet(xs.CostTarget, "cost target"); err != nil {
		return nil, err
	}
	for _, n := range []*nn.Network{x.cq, x.tq} {
		if err := checkShape(n, inputs, 1, "cost critic"); err != nil {
			return nil, err
		}
	}
	o, err := readOpt(xs.CostOpt, "cost critic")
	if err != nil {
		return nil, err
	}
	x.step = nn.Step{Optimizer: o, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
	x.dual = xs.Dual
	if err := x.dual.Check("sac: checkpoint"); err != nil {
		return nil, err
	}
	if x.dual.Lambda != xs.Lambda {
		return nil, fmt.Errorf("sac: checkpoint multiplier %v differs from its controller state %v", xs.Lambda, x.dual.Lambda)
	}
	if math.IsNaN(xs.EpisodeCost) || math.IsInf(xs.EpisodeCost, 0) || xs.EpisodeCost < 0 {
		return nil, fmt.Errorf("sac: checkpoint episode cost %v is not a finite cost", xs.EpisodeCost)
	}
	x.lambda, x.epCost, x.costs = xs.Lambda, xs.EpisodeCost, slices.Clone(xs.Costs)
	return x, nil
}
