package td3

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
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// checkpointVersion is the version of the checkpoint format.
const checkpointVersion = 1

// Checkpoint is the state of a TD3 run between two environment steps: the policy
// and its target, the critics and their targets, the optimizer states, the update
// counter that sets when the policy is updated, the replay log, the random
// sources, the counters, and the state of the environment when it has a snapshot.
// Resume continues the run from it.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it.
type Checkpoint struct {
	Version       int                     `json:"version"`
	Steps         int                     `json:"steps"`
	Updates       int                     `json:"updates"`
	PolicyUpdates int                     `json:"policy_updates"`
	Obs           []float64               `json:"obs,omitempty"`
	Episode       float64                 `json:"episode"`
	Returns       []float64               `json:"returns,omitempty"`
	EpisodeLog    []transition.Transition `json:"episode_log,omitempty"`
	Buffer        transition.LogState     `json:"buffer"`
	Actor         []byte                  `json:"actor"`
	TargetActor   []byte                  `json:"target_actor"`
	Critics       [][]byte                `json:"critics"`
	TargetCritics [][]byte                `json:"target_critics"`
	CriticOpts    [][]byte                `json:"critic_optimizers"`
	ActorOpt      []byte                  `json:"actor_optimizer"`
	EnvRng        []byte                  `json:"env_rng"`
	NetRng        []byte                  `json:"net_rng"`
	ExploreRng    []byte                  `json:"explore_rng"`
	BatchRng      []byte                  `json:"batch_rng"`
	Env           []byte                  `json:"env,omitempty"`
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
		return nil, fmt.Errorf("td3: checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("td3: checkpoint version %d is not supported; this library reads version %d", c.Version, checkpointVersion)
	}
	if c.Steps < 0 || c.Updates < 0 || c.PolicyUpdates < 0 {
		return nil, fmt.Errorf("td3: checkpoint has %d steps, %d critic and %d policy updates; none may be negative", c.Steps, c.Updates, c.PolicyUpdates)
	}
	if len(c.Obs) == 0 {
		return nil, errors.New("td3: checkpoint has no observation")
	}
	if len(c.Actor) == 0 || len(c.TargetActor) == 0 || len(c.ActorOpt) == 0 {
		return nil, errors.New("td3: checkpoint has no policy, target policy or policy optimizer")
	}
	if len(c.Critics) == 0 || len(c.TargetCritics) != len(c.Critics) || len(c.CriticOpts) != len(c.Critics) {
		return nil, fmt.Errorf("td3: checkpoint has %d critics, %d targets and %d optimizers", len(c.Critics), len(c.TargetCritics), len(c.CriticOpts))
	}
	return &c, nil
}

// netBytes stores a network in the gopher-learn format. Writing to a buffer
// cannot fail.
func netBytes(n *nn.Network) []byte {
	var buf bytes.Buffer
	must.OK(persist.WriteNetwork(&buf, n))
	return buf.Bytes()
}

// optBytes stores the optimizer of a step; every optimizer of a run can be stored.
func optBytes(s nn.Step) []byte {
	b, err := nn.MarshalOptimizer(s.Optimizer)
	must.OK(err)
	return b
}

// readNet reads a stored network; what names it in the error.
func readNet(b []byte, what string) (*nn.Network, error) {
	n, err := persist.ReadNetwork(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("td3: checkpoint %s: %w", what, err)
	}
	return n, nil
}

// readOpt reads a stored optimizer; what names it in the error.
func readOpt(b []byte, what string) (nn.Optimizer, error) {
	o, err := nn.UnmarshalOptimizer(b)
	if err != nil {
		return nil, fmt.Errorf("td3: checkpoint %s optimizer: %w", what, err)
	}
	return o, nil
}

// checkShape refuses a stored network whose sizes differ from the config's.
func checkShape(n *nn.Network, in, out int, what string) error {
	if n.InputSize() != in || n.OutputSize() != out {
		return fmt.Errorf("td3: checkpoint %s takes %d values and gives %d, the config needs %d and %d",
			what, n.InputSize(), n.OutputSize(), in, out)
	}
	return nil
}

// runState is what a run holds between steps; a checkpoint saves it.
type runState struct {
	obs        []float64
	u          *updater
	buffer     *transition.Log
	res        *Result
	episode    float64
	episodeLog []transition.Transition
	envSrc     *rand.PCG
	netSrc     *rand.PCG
	exploreSrc *rand.PCG
	batchSrc   *rand.PCG
	netRng     *rand.Rand
	exploreRng *rand.Rand
	e          env.Env
}

// checkpoint copies the run state into a Checkpoint.
func (s runState) checkpoint() (*Checkpoint, error) {
	u := s.u
	c := &Checkpoint{
		Steps: s.res.Steps, Updates: s.res.Updates, PolicyUpdates: u.updates,
		Obs:     slices.Clone(s.obs),
		Episode: s.episode, Returns: slices.Clone(s.res.Returns),
		EpisodeLog:  slices.Clone(s.episodeLog),
		Buffer:      s.buffer.State(),
		Actor:       netBytes(u.actor),
		TargetActor: netBytes(u.targetActor),
		ActorOpt:    optBytes(u.actorStep),
	}
	for i, cr := range u.critics {
		c.Critics = append(c.Critics, netBytes(cr))
		c.TargetCritics = append(c.TargetCritics, netBytes(u.targetCritics[i]))
		c.CriticOpts = append(c.CriticOpts, optBytes(u.criticSteps[i]))
	}
	// A PCG always marshals.
	c.EnvRng, _ = s.envSrc.MarshalBinary()
	c.NetRng, _ = s.netSrc.MarshalBinary()
	c.ExploreRng, _ = s.exploreSrc.MarshalBinary()
	c.BatchRng, _ = s.batchSrc.MarshalBinary()
	var err error
	c.Env, err = env.SnapshotOf(s.e)
	if errors.Is(err, errors.ErrUnsupported) {
		c.Env, err = nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("td3: checkpoint environment: %w", err)
	}
	return c, nil
}

// restore rebuilds the run state of c for cfg. The random sources are set in
// place; the networks and optimizers are the stored ones.
func (c *Checkpoint) restore(e env.Env, cfg Config, box space.Box, s runState) (runState, error) {
	d := e.ObservationSpace().Dim()
	if len(c.Obs) != d {
		return runState{}, fmt.Errorf("td3: checkpoint observation has %d elements, the environment has %d", len(c.Obs), d)
	}
	if len(c.Critics) != cfg.critics() {
		return runState{}, fmt.Errorf("td3: checkpoint has %d critics, the config has %d", len(c.Critics), cfg.critics())
	}
	// Building the networks draws from the sources, so the stored states are set
	// after the build, and a throwaway source does the build.
	throw := rand.New(rand.NewPCG(0, 0))
	u, err := newUpdater(cfg, box, d, throw, throw)
	if err != nil {
		return runState{}, err
	}
	dim := len(u.scale)
	for _, src := range []struct {
		s    *rand.PCG
		b    []byte
		what string
	}{{s.envSrc, c.EnvRng, "environment"}, {s.netSrc, c.NetRng, "network"},
		{s.exploreSrc, c.ExploreRng, "exploration"}, {s.batchSrc, c.BatchRng, "batch"}} {
		if err := src.s.UnmarshalBinary(src.b); err != nil {
			return runState{}, fmt.Errorf("td3: checkpoint %s random source: %w", src.what, err)
		}
	}
	if u.actor, err = readNet(c.Actor, "policy"); err != nil {
		return runState{}, err
	}
	if err := checkShape(u.actor, d, dim, "policy"); err != nil {
		return runState{}, err
	}
	if u.targetActor, err = readNet(c.TargetActor, "target policy"); err != nil {
		return runState{}, err
	}
	if err := checkShape(u.targetActor, d, dim, "target policy"); err != nil {
		return runState{}, err
	}
	if u.actorStep.Optimizer, err = readOpt(c.ActorOpt, "policy"); err != nil {
		return runState{}, err
	}
	u.actorStep.Rand, u.actorStep.LearningRate, u.actorStep.ClipNorm = s.netRng, cfg.LearningRate, cfg.MaxGradNorm
	u.critics = make([]*nn.Network, len(c.Critics))
	u.targetCritics = make([]*nn.Network, len(c.Critics))
	u.criticSteps = make([]nn.Step, len(c.Critics))
	for i := range c.Critics {
		if u.critics[i], err = readNet(c.Critics[i], "critic"); err != nil {
			return runState{}, err
		}
		if err := checkShape(u.critics[i], d+dim, 1, "critic"); err != nil {
			return runState{}, err
		}
		if u.targetCritics[i], err = readNet(c.TargetCritics[i], "target critic"); err != nil {
			return runState{}, err
		}
		if err := checkShape(u.targetCritics[i], d+dim, 1, "target critic"); err != nil {
			return runState{}, err
		}
		o, err := readOpt(c.CriticOpts[i], "critic")
		if err != nil {
			return runState{}, err
		}
		u.criticSteps[i] = nn.Step{Optimizer: o, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: s.netRng}
	}
	u.updates = c.PolicyUpdates
	u.rng = s.exploreRng
	out := runState{
		u: u, episode: c.Episode, episodeLog: slices.Clone(c.EpisodeLog),
		res: &Result{Actor: u.actor, Center: u.center, Scale: u.scale,
			Returns: slices.Clone(c.Returns), Steps: c.Steps, Updates: c.Updates},
		envSrc: s.envSrc, netSrc: s.netSrc, exploreSrc: s.exploreSrc, batchSrc: s.batchSrc,
		netRng: s.netRng, exploreRng: s.exploreRng, e: e,
	}
	if out.buffer, err = transition.RestoreLog(c.Buffer); err != nil {
		return runState{}, fmt.Errorf("td3: checkpoint replay: %w", err)
	}
	if out.buffer.Capacity() != cfg.BufferSize {
		return runState{}, fmt.Errorf("td3: checkpoint replay holds %d transitions, the config %d", out.buffer.Capacity(), cfg.BufferSize)
	}
	if c.Env != nil {
		if err := env.RestoreOf(e, c.Env); err != nil {
			return runState{}, fmt.Errorf("td3: checkpoint environment: %w", err)
		}
		out.obs = slices.Clone(c.Obs)
	} // else obs stays nil: the run starts a new episode
	return out, nil
}
