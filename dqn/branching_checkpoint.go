package dqn

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/transition"
)

// branchCheckpointVersion is the version of the branching checkpoint format.
const branchCheckpointVersion = 1

// BranchCheckpoint is the state of a TrainBranching run: the network and its
// target, the optimizer, the replay log, the counters and returns, the random
// sources, and the environment's state when it has a snapshot. Write and
// ReadBranchCheckpoint store it as versioned JSON; ResumeBranching continues the
// run from it.
type BranchCheckpoint struct {
	Version    int                 `json:"version"`
	Sizes      []int               `json:"sizes"`
	Steps      int                 `json:"steps"`
	Updates    int                 `json:"updates"`
	Obs        []float64           `json:"obs,omitempty"`
	Episode    float64             `json:"episode"`
	Returns    []float64           `json:"returns"`
	Q          []byte              `json:"q"`
	Target     []byte              `json:"target"`
	Optimizer  []byte              `json:"optimizer"`
	Replay     transition.LogState `json:"replay"`
	EnvRng     []byte              `json:"env_rng"`
	NetRng     []byte              `json:"net_rng"`
	ExploreRng []byte              `json:"explore_rng"`
	BatchRng   []byte              `json:"batch_rng"`
	Env        []byte              `json:"env,omitempty"`
}

// HasEnvState reports whether the checkpoint holds the state of the environment.
func (c *BranchCheckpoint) HasEnvState() bool { return c.Env != nil }

// Write stores the checkpoint as JSON.
func (c *BranchCheckpoint) Write(w io.Writer) error {
	c.Version = branchCheckpointVersion
	if err := json.NewEncoder(w).Encode(c); err != nil {
		return fmt.Errorf("dqn: write branching checkpoint: %w", err)
	}
	return nil
}

// ReadBranchCheckpoint reads a checkpoint written by Write.
func ReadBranchCheckpoint(r io.Reader) (*BranchCheckpoint, error) {
	var c BranchCheckpoint
	if err := json.NewDecoder(r).Decode(&c); err != nil {
		return nil, fmt.Errorf("dqn: read branching checkpoint: %w", err)
	}
	if c.Version != branchCheckpointVersion {
		return nil, fmt.Errorf("dqn: branching checkpoint version %d is not supported; this library reads version %d", c.Version, branchCheckpointVersion)
	}
	return &c, nil
}

// branchState is what a branching run holds between steps.
type branchState struct {
	obs        []float64
	episode    float64
	q, target  *nn.Network
	step       nn.Step
	buffer     *transition.Log
	res        *BranchResult
	sizes      []int
	envSrc     *rand.PCG
	netSrc     *rand.PCG
	exploreSrc *rand.PCG
	batchSrc   *rand.PCG
	e          env.Env
}

// checkpoint copies the run state into a BranchCheckpoint.
func (s *branchState) checkpoint() (*BranchCheckpoint, error) {
	opt, err := nn.MarshalOptimizer(s.step.Optimizer)
	if err != nil {
		return nil, fmt.Errorf("dqn: checkpoint optimizer: %w", err)
	}
	c := &BranchCheckpoint{
		Sizes: slices.Clone(s.sizes), Steps: s.res.Steps, Updates: s.res.Updates,
		Obs: slices.Clone(s.obs), Episode: s.episode, Returns: slices.Clone(s.res.Returns),
		Q: netBytes(s.q), Target: netBytes(s.target), Optimizer: opt, Replay: s.buffer.State(),
	}
	// MarshalBinary of a PCG cannot fail.
	c.EnvRng, _ = s.envSrc.MarshalBinary()
	c.NetRng, _ = s.netSrc.MarshalBinary()
	c.ExploreRng, _ = s.exploreSrc.MarshalBinary()
	c.BatchRng, _ = s.batchSrc.MarshalBinary()
	c.Env, err = env.SnapshotOf(s.e)
	if errors.Is(err, errors.ErrUnsupported) {
		c.Env, c.Obs = nil, nil
	} else if err != nil {
		return nil, fmt.Errorf("dqn: checkpoint environment: %w", err)
	}
	return c, nil
}

// restore fills s from the checkpoint after checking it against cfg and the
// environment in s. netRng drives the restored optimizer step.
func (c *BranchCheckpoint) restore(s *branchState, cfg Config, netRng *rand.Rand) error {
	if !slices.Equal(c.Sizes, s.sizes) {
		return fmt.Errorf("dqn: branching checkpoint has action sizes %v, the environment %v", c.Sizes, s.sizes)
	}
	if c.Steps < 0 || c.Updates < 0 || c.Updates > c.Steps {
		return fmt.Errorf("dqn: branching checkpoint counters are not usable: %d steps, %d updates", c.Steps, c.Updates)
	}
	inputs := s.e.ObservationSpace().Dim()
	outputs := 0
	for _, n := range s.sizes {
		outputs += n
	}
	var err error
	if s.q, err = readNet(c.Q, "network"); err != nil {
		return err
	}
	if s.target, err = readNet(c.Target, "target"); err != nil {
		return err
	}
	for _, n := range []struct {
		net  *nn.Network
		what string
	}{{s.q, "network"}, {s.target, "target"}} {
		if n.net.InputSize() != inputs || n.net.OutputSize() != outputs {
			return fmt.Errorf("dqn: branching checkpoint %s takes %d inputs and gives %d outputs, the run needs %d and %d",
				n.what, n.net.InputSize(), n.net.OutputSize(), inputs, outputs)
		}
	}
	opt, err := nn.UnmarshalOptimizer(c.Optimizer)
	if err != nil {
		return fmt.Errorf("dqn: branching checkpoint optimizer: %w", err)
	}
	s.step = nn.Step{Optimizer: opt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: netRng}
	if s.buffer, err = transition.RestoreLog(c.Replay); err != nil {
		return fmt.Errorf("dqn: branching checkpoint replay: %w", err)
	}
	if s.buffer.Capacity() != cfg.BufferSize {
		return fmt.Errorf("dqn: branching checkpoint replay holds %d transitions, the config %d", s.buffer.Capacity(), cfg.BufferSize)
	}
	for _, r := range []struct {
		src  *rand.PCG
		b    []byte
		what string
	}{{s.envSrc, c.EnvRng, "environment"}, {s.netSrc, c.NetRng, "network"}, {s.exploreSrc, c.ExploreRng, "exploration"}, {s.batchSrc, c.BatchRng, "batch"}} {
		if err := restoreSource(r.src, r.b, r.what); err != nil {
			return err
		}
	}
	s.res = &BranchResult{Q: s.q, Sizes: s.sizes, Steps: c.Steps, Updates: c.Updates, Returns: slices.Clone(c.Returns)}
	s.episode = c.Episode
	s.obs = nil
	if c.Env != nil {
		if len(c.Obs) != inputs {
			return fmt.Errorf("dqn: branching checkpoint observation has %d elements, the environment %d", len(c.Obs), inputs)
		}
		if err := env.RestoreOf(s.e, c.Env); err != nil {
			return fmt.Errorf("dqn: branching checkpoint environment: %w", err)
		}
		s.obs = slices.Clone(c.Obs)
	}
	return nil
}
