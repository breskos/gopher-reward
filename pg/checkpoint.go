package pg

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/env"
	lag "github.com/breskos/gopher-reward/internal/lagrange"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// checkpointVersion is the version of the checkpoint format. ReadCheckpoint reads
// only this version.
const checkpointVersion = 1

// Checkpoint is the state of a training run at the end of an update: the two
// networks, the optimizers, the three random sources, the counters and the
// returns so far, and the state of the environment when it has one (see
// [env.Snapshotter]). Resume continues the run from it.
//
// A checkpoint is complete: it holds copies of the networks and the optimizer
// states as they were when it was taken. The normalization statistics of
// [env.NormalizeObs] are not part of it; save them with [env.ObsStats.Write] and
// give the restored statistics to the wrapper when resuming.
type Checkpoint struct {
	method        Method
	actions, dim  int
	sizes         []int
	steps, update int
	obs           []float64
	episodeReturn float64
	returns       []float64
	valueMean     float64
	valueStd      float64
	actor, critic []byte // the networks, in the gopher-learn format
	actorOpt      []byte // nn.MarshalOptimizer
	criticOpt     []byte
	envRng        []byte // rand.PCG, binary
	netRng        []byte
	batchRng      []byte
	envState      []byte // nil when the environment has no snapshot
	lambda        float64
	dual          *lag.State // the multiplier's controller; nil in checkpoints written before it
	episodeCost   float64
	costCritic    []byte // nil without a Constraint
	costOpt       []byte
	extraCosts    []costFile // the constraints after the first, with Constraints
	sde           *sdeFile   // nil without GSDE
}

// costFile is the stored state of one constraint after the first.
type costFile struct {
	Lambda      float64   `json:"lambda"`
	Dual        lag.State `json:"dual"`
	EpisodeCost float64   `json:"episode_cost"`
	CostCritic  []byte    `json:"cost_critic"`
	CostOpt     []byte    `json:"cost_optimizer"`
}

// Steps returns the environment steps the run had taken.
func (c *Checkpoint) Steps() int { return c.steps }

// Updates returns the number of updates the run had completed.
func (c *Checkpoint) Updates() int { return c.update }

// HasEnvState reports whether the checkpoint holds the state of the environment.
// Without it a resumed run starts a new episode, so its returns differ from an
// uninterrupted run.
func (c *Checkpoint) HasEnvState() bool { return c.envState != nil }

// checkpointFile is the stored form. Byte slices are written as base64 by
// encoding/json.
type checkpointFile struct {
	Version       int        `json:"version"`
	Method        int        `json:"method"`
	Actions       int        `json:"actions"`
	Dim           int        `json:"dim"`
	Sizes         []int      `json:"sizes,omitempty"`
	Steps         int        `json:"steps"`
	Update        int        `json:"update"`
	Obs           []float64  `json:"obs"`
	EpisodeReturn float64    `json:"episode_return"`
	Returns       []float64  `json:"returns"`
	ValueMean     float64    `json:"value_mean"`
	ValueStd      float64    `json:"value_std"`
	Actor         []byte     `json:"actor"`
	Critic        []byte     `json:"critic"`
	ActorOpt      []byte     `json:"actor_optimizer"`
	CriticOpt     []byte     `json:"critic_optimizer"`
	EnvRng        []byte     `json:"env_rng"`
	NetRng        []byte     `json:"net_rng"`
	BatchRng      []byte     `json:"batch_rng"`
	EnvState      []byte     `json:"env_state,omitempty"`
	Lambda        float64    `json:"lambda,omitempty"`
	Dual          *lag.State `json:"dual,omitempty"`
	EpisodeCost   float64    `json:"episode_cost,omitempty"`
	CostCritic    []byte     `json:"cost_critic,omitempty"`
	CostOpt       []byte     `json:"cost_optimizer,omitempty"`
	ExtraCosts    []costFile `json:"extra_costs,omitempty"`
	SDE           *sdeFile   `json:"sde,omitempty"`
}

// Write stores the checkpoint as versioned JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	return json.NewEncoder(w).Encode(checkpointFile{
		Version: checkpointVersion, Method: int(c.method), Actions: c.actions, Dim: c.dim, Sizes: c.sizes,
		Steps: c.steps, Update: c.update, Obs: c.obs, EpisodeReturn: c.episodeReturn,
		Returns: c.returns, ValueMean: c.valueMean, ValueStd: c.valueStd,
		Actor: c.actor, Critic: c.critic, ActorOpt: c.actorOpt, CriticOpt: c.criticOpt,
		EnvRng: c.envRng, NetRng: c.netRng, BatchRng: c.batchRng, EnvState: c.envState,
		Lambda: c.lambda, Dual: c.dual, EpisodeCost: c.episodeCost, CostCritic: c.costCritic, CostOpt: c.costOpt,
		ExtraCosts: c.extraCosts, SDE: c.sde,
	})
}

// ReadCheckpoint reads a checkpoint written by [Checkpoint.Write]. It checks the
// version and the fields it can check before the run starts; the networks and
// the optimizer states are checked when the run resumes.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var f checkpointFile
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("pg: checkpoint: %w", err)
	}
	if f.Version != checkpointVersion {
		return nil, fmt.Errorf("pg: checkpoint version %d is not supported; this library reads version %d", f.Version, checkpointVersion)
	}
	m := Method(f.Method)
	if m != PPO && m != A2C && m != TRPO {
		return nil, fmt.Errorf("pg: checkpoint has method %d; it must be PPO, A2C or TRPO", f.Method)
	}
	if f.Actions < 0 || f.Dim < 0 {
		return nil, errors.New("pg: checkpoint has a negative action count or dimension")
	}
	kinds := 0
	for _, has := range []bool{f.Actions > 0, f.Dim > 0, len(f.Sizes) > 0} {
		if has {
			kinds++
		}
	}
	if kinds != 1 {
		return nil, fmt.Errorf("pg: checkpoint has %d actions, a Box of %d dimensions and %d multi-discrete dimensions; a run has exactly one of them", f.Actions, f.Dim, len(f.Sizes))
	}
	for k, n := range f.Sizes {
		if n < 1 {
			return nil, fmt.Errorf("pg: checkpoint multi-discrete dimension %d has %d choices; it needs at least one", k, n)
		}
	}
	if f.Steps < 0 || f.Update < 0 {
		return nil, fmt.Errorf("pg: checkpoint has %d steps and %d updates; both must be zero or more", f.Steps, f.Update)
	}
	if len(f.Obs) == 0 {
		return nil, errors.New("pg: checkpoint has no observation")
	}
	if !(f.ValueStd > 0) {
		return nil, fmt.Errorf("pg: checkpoint value deviation is %v; it must be positive", f.ValueStd)
	}
	for name, b := range map[string][]byte{
		"actor": f.Actor, "critic": f.Critic, "actor optimizer": f.ActorOpt, "critic optimizer": f.CriticOpt,
		"environment random source": f.EnvRng, "network random source": f.NetRng, "batch random source": f.BatchRng,
	} {
		if len(b) == 0 {
			return nil, fmt.Errorf("pg: checkpoint has no %s", name)
		}
	}
	return &Checkpoint{
		method: m, actions: f.Actions, dim: f.Dim, sizes: f.Sizes, steps: f.Steps, update: f.Update,
		obs: f.Obs, episodeReturn: f.EpisodeReturn, returns: f.Returns,
		valueMean: f.ValueMean, valueStd: f.ValueStd,
		actor: f.Actor, critic: f.Critic, actorOpt: f.ActorOpt, criticOpt: f.CriticOpt,
		envRng: f.EnvRng, netRng: f.NetRng, batchRng: f.BatchRng, envState: f.EnvState,
		lambda: f.Lambda, dual: f.Dual, episodeCost: f.EpisodeCost, costCritic: f.CostCritic, costOpt: f.CostOpt,
		extraCosts: f.ExtraCosts, sde: f.SDE,
	}, nil
}

// runState is what a run holds between updates, the part a checkpoint saves.
type runState struct {
	cfg           Config
	actions, dim  int
	sizes         []int
	obs           []float64
	episodeReturn float64
	res           *Result
	vn            valueScale
	update        int
	actorStep     nn.Step
	criticStep    nn.Step
	envSrc        *rand.PCG
	netSrc        *rand.PCG
	batchSrc      *rand.PCG
	e             env.Env
	lg            *costSet  // nil without a constraint
	sde           *sdeState // nil without GSDE
}

// checkpoint copies the state of the run, as it is now, into a Checkpoint.
func (s *runState) checkpoint() (*Checkpoint, error) {
	actor := netBytes(s.res.Actor)
	critic := netBytes(s.res.Critic)
	actorOpt, err := nn.MarshalOptimizer(s.actorStep.Optimizer)
	if err != nil {
		return nil, fmt.Errorf("pg: checkpoint: actor optimizer: %w", err)
	}
	criticOpt, err := nn.MarshalOptimizer(s.criticStep.Optimizer)
	if err != nil {
		return nil, fmt.Errorf("pg: checkpoint: critic optimizer: %w", err)
	}
	envRng, err := s.envSrc.MarshalBinary() // always nil error, see the random source type
	must.OK(err)
	netRng, err := s.netSrc.MarshalBinary()
	must.OK(err)
	batchRng, err := s.batchSrc.MarshalBinary()
	must.OK(err)
	envState, err := env.SnapshotOf(s.e)
	if errors.Is(err, errors.ErrUnsupported) {
		envState, err = nil, nil // the environment has no snapshot: a resumed run starts an episode
	}
	if err != nil {
		return nil, fmt.Errorf("pg: checkpoint: environment: %w", err)
	}
	var costCritic, costOpt []byte
	var lambda, episodeCost float64
	var dual *lag.State
	var extra []costFile
	if s.lg != nil {
		for k, l := range s.lg.terms {
			opt, err := nn.MarshalOptimizer(l.step.Optimizer)
			if err != nil {
				return nil, fmt.Errorf("pg: checkpoint: cost optimizer: %w", err)
			}
			if k == 0 {
				st := l.state
				dual = &st
				costCritic, costOpt = netBytes(l.critic), opt
				lambda, episodeCost = l.lambda, l.episodeCost
				continue
			}
			extra = append(extra, costFile{Lambda: l.lambda, Dual: l.state, EpisodeCost: l.episodeCost, CostCritic: netBytes(l.critic), CostOpt: opt})
		}
	}
	var sde *sdeFile
	if s.sde != nil {
		sde = s.sde.file()
	}
	return &Checkpoint{
		sde:    sde,
		lambda: lambda, dual: dual, episodeCost: episodeCost, costCritic: costCritic, costOpt: costOpt,
		extraCosts: extra,
		method:     s.cfg.Method, actions: s.actions, dim: s.dim, sizes: slices.Clone(s.sizes),
		steps: s.res.Steps, update: s.update,
		obs:           append([]float64(nil), s.obs...),
		episodeReturn: s.episodeReturn,
		returns:       append([]float64(nil), s.res.Returns...),
		valueMean:     s.vn.mean, valueStd: s.vn.std,
		actor: actor, critic: critic, actorOpt: actorOpt, criticOpt: criticOpt,
		envRng: envRng, netRng: netRng, batchRng: batchRng, envState: envState,
	}, nil
}

// netBytes stores a network in the gopher-learn format. Writing to a buffer does
// not fail for a network the algorithms built.
func netBytes(n *nn.Network) []byte {
	var buf bytes.Buffer
	must.OK(persist.WriteNetwork(&buf, n))
	return buf.Bytes()
}

// restoreNetwork reads a network stored by netBytes.
func restoreNetwork(b []byte, what string) (*nn.Network, error) {
	n, err := persist.ReadNetwork(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("pg: checkpoint %s: %w", what, err)
	}
	return n, nil
}

// restoreSource sets a random source from its binary state.
func restoreSource(src *rand.PCG, b []byte, what string) error {
	if err := src.UnmarshalBinary(b); err != nil {
		return fmt.Errorf("pg: checkpoint %s random source: %w", what, err)
	}
	return nil
}

// restoreRun restores the run state of from for run. It returns the observation
// the run continues from, or nil when the environment has no snapshot and the
// episode must start again; the restored networks, counters and optimizers;
// and the value scale and episode return the run keeps. The random sources are
// set in place, so the generators built on them continue from the saved state.
func restoreRun(e env.Env, cfg Config, nActs, dim int, sizes []int, from *Checkpoint,
	envSrc, netSrc, batchSrc *rand.PCG, netRng *rand.Rand,
) (obs []float64, res *Result, vn valueScale, update int, episodeReturn float64, actorStep, criticStep nn.Step, err error) {
	switch {
	case from.method != cfg.Method:
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint was taken with %v, the config says %v", from.method, cfg.Method)
	case from.actions != nActs || from.dim != dim:
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint has %d actions and a Box of %d dimensions, the environment has %d and %d", from.actions, from.dim, nActs, dim)
	case !slices.Equal(from.sizes, sizes):
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint has multi-discrete sizes %v, the environment has %v", from.sizes, sizes)
	}
	if sp, ok := e.ObservationSpace().(space.Box); ok && len(from.obs) != sp.Dim() {
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint observation has %d elements, the environment has %d", len(from.obs), sp.Dim())
	}
	actor, err := restoreNetwork(from.actor, "actor")
	if err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, err
	}
	critic, err := restoreNetwork(from.critic, "critic")
	if err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, err
	}
	actorOpt, err := nn.UnmarshalOptimizer(from.actorOpt)
	if err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint actor optimizer: %w", err)
	}
	criticOpt, err := nn.UnmarshalOptimizer(from.criticOpt)
	if err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint critic optimizer: %w", err)
	}
	if err := restoreSource(envSrc, from.envRng, "environment"); err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, err
	}
	if err := restoreSource(netSrc, from.netRng, "network"); err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, err
	}
	if err := restoreSource(batchSrc, from.batchRng, "batch"); err != nil {
		return nil, nil, vn, 0, 0, actorStep, criticStep, err
	}
	if from.envState != nil {
		if err := env.RestoreOf(e, from.envState); err != nil {
			return nil, nil, vn, 0, 0, actorStep, criticStep, fmt.Errorf("pg: checkpoint environment: %w", err)
		}
		obs = append([]float64(nil), from.obs...)
		episodeReturn = from.episodeReturn
	}
	res = &Result{Actor: actor, Critic: critic, Returns: append([]float64(nil), from.returns...), Steps: from.steps}
	vn = valueScale{mean: from.valueMean, std: from.valueStd}
	actorStep = nn.Step{Optimizer: actorOpt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
	criticStep = nn.Step{Optimizer: criticOpt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
	return obs, res, vn, from.update + 1, episodeReturn, actorStep, criticStep, nil
}

// restoreGSDE restores the state-dependent noise of from. It returns nil when
// the run has none; a checkpoint and a config that disagree are an error.
func restoreGSDE(cfg Config, from *Checkpoint, actor *nn.Network, dim int) (*sdeState, error) {
	if cfg.GSDE != (from.sde != nil) {
		return nil, errors.New("pg: checkpoint and config disagree on GSDE: resume with the setting the run was started with")
	}
	if from.sde == nil {
		return nil, nil
	}
	if actor.OutputSize() != dim || len(actor.Layers) < 2 {
		return nil, fmt.Errorf("pg: checkpoint actor has %d outputs and %d layers; GSDE needs the %d means and a hidden layer", actor.OutputSize(), len(actor.Layers), dim)
	}
	return restoreSDE(from.sde, sdeBody(actor).OutputSize(), dim)
}

// restoreConstraint restores the constraint state of from. It returns nil when
// the run has no constraint; a checkpoint with a constraint state and a run
// without one, a different number of constraints, or the other way round, is an
// error.
func restoreConstraint(cfg Config, from *Checkpoint, netRng *rand.Rand) (*costSet, error) {
	cs := cfg.constraints()
	if (cs != nil) != (from.costCritic != nil) {
		return nil, errors.New("pg: checkpoint and config disagree on the Constraint: resume with the constraint the run was started with")
	}
	if cs == nil {
		if len(from.extraCosts) > 0 {
			return nil, errors.New("pg: checkpoint has the state of several constraints but none came with it")
		}
		return nil, nil
	}
	if len(from.extraCosts) != len(cs)-1 {
		return nil, fmt.Errorf("pg: checkpoint holds %d constraints, the config has %d; resume with the constraints the run was started with", len(from.extraCosts)+1, len(cs))
	}
	first := from.dual
	if first == nil {
		st := lag.FromLambda(from.lambda)
		first = &st
	}
	files := append([]costFile{{Lambda: from.lambda, Dual: *first, EpisodeCost: from.episodeCost, CostCritic: from.costCritic, CostOpt: from.costOpt}}, from.extraCosts...)
	set := &costSet{}
	for k, f := range files {
		lg, err := restoreTerm(cs[k], f, cfg, netRng)
		if err != nil {
			return nil, err
		}
		set.terms = append(set.terms, lg)
	}
	return set, nil
}

// restoreTerm restores one constraint.
func restoreTerm(c Constraint, f costFile, cfg Config, netRng *rand.Rand) (*lagrange, error) {
	critic, err := restoreNetwork(f.CostCritic, "cost critic")
	if err != nil {
		return nil, err
	}
	opt, err := nn.UnmarshalOptimizer(f.CostOpt)
	if err != nil {
		return nil, fmt.Errorf("pg: checkpoint cost optimizer: %w", err)
	}
	lg := newLagrange(c, critic, nn.Step{Optimizer: opt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng})
	lg.state = f.Dual
	if err := lg.state.Check("pg: checkpoint"); err != nil {
		return nil, err
	}
	if lg.state.Lambda != f.Lambda {
		return nil, fmt.Errorf("pg: checkpoint multiplier %v differs from its controller state %v", f.Lambda, lg.state.Lambda)
	}
	if f.EpisodeCost < 0 {
		return nil, fmt.Errorf("pg: checkpoint episode cost %v is negative", f.EpisodeCost)
	}
	lg.lambda = f.Lambda
	lg.episodeCost = f.EpisodeCost
	return lg, nil
}
