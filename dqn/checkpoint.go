package dqn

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
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/transition"
)

// checkpointVersion is the version of the checkpoint format.
const checkpointVersion = 1

// Checkpoint is the state of a Q-learning run between two environment steps: the
// networks of the learner and of the target, the optimizer states, the replay
// buffer, the n-step window, the random sources, the counters, and the state of
// the environment when it has a snapshot (see [env.Snapshotter]). Resume
// continues the run from it.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it, which check the version.
type Checkpoint struct {
	Version       int                     `json:"version"`
	Steps         int                     `json:"steps"`
	Updates       int                     `json:"updates"`
	Obs           []float64               `json:"obs,omitempty"`
	EpisodeReturn float64                 `json:"episode_return"`
	Returns       []float64               `json:"returns,omitempty"`
	Window        []pendingState          `json:"window,omitempty"`
	EpisodeLog    []transition.Transition `json:"episode_log,omitempty"`
	Q             learnerState            `json:"q"`
	Target        learnerState            `json:"target"`
	Best          *learnerState           `json:"best,omitempty"`
	BestScore     float64                 `json:"best_score,omitempty"`
	BestStep      int                     `json:"best_step,omitempty"`
	Optimizer     []byte                  `json:"optimizer"`
	Replay        replayState             `json:"replay"`
	EnvRng        []byte                  `json:"env_rng"`
	NetRng        []byte                  `json:"net_rng"`
	ExploreRng    []byte                  `json:"explore_rng"`
	BatchRng      []byte                  `json:"batch_rng"`
	Env           []byte                  `json:"env,omitempty"`
}

// HasEnvState reports whether the checkpoint holds the state of the environment.
// Without it a resumed run starts a new episode.
func (c *Checkpoint) HasEnvState() bool { return c.Env != nil }

// Write stores the checkpoint as JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadCheckpoint reads a checkpoint written by Write. It checks the version and
// the fields that can be checked without the environment; the networks are
// checked when the run resumes.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var c Checkpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("dqn: checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("dqn: checkpoint version %d is not supported; this library reads version %d", c.Version, checkpointVersion)
	}
	if c.Steps < 0 || c.Updates < 0 {
		return nil, fmt.Errorf("dqn: checkpoint has %d steps and %d updates; both must be zero or more", c.Steps, c.Updates)
	}
	if len(c.Obs) == 0 {
		return nil, errors.New("dqn: checkpoint has no observation")
	}
	for name, b := range map[string][]byte{
		"optimizer": c.Optimizer, "environment random source": c.EnvRng,
		"network random source": c.NetRng, "exploration random source": c.ExploreRng,
		"batch random source": c.BatchRng,
	} {
		if len(b) == 0 {
			return nil, fmt.Errorf("dqn: checkpoint has no %s", name)
		}
	}
	return &c, nil
}

// pendingState is the stored form of a pending step of the n-step window.
type pendingState struct {
	State  []float64 `json:"state"`
	Action int       `json:"action"`
	Reward float64   `json:"reward"`
}

// learnerState is the stored form of a learner: the plain network, or the trunk,
// the head and the noise of a network learner with its optimizer.
type learnerState struct {
	Kind   string    `json:"kind"` // "plain" or "net"
	Q      []byte    `json:"q,omitempty"`
	Trunk  []byte    `json:"trunk,omitempty"`
	Head   []byte    `json:"head,omitempty"`
	Noisy  bool      `json:"noisy,omitempty"`
	SigW   []float64 `json:"sig_w,omitempty"`
	SigB   []float64 `json:"sig_b,omitempty"`
	EpsIn  []float64 `json:"eps_in,omitempty"`
	EpsOut []float64 `json:"eps_out,omitempty"`
	SigOpt []byte    `json:"sig_optimizer,omitempty"`
	// Support holds the atoms of a categorical learner; it is checked against the
	// configuration on resume.
	Support []float64 `json:"support,omitempty"`
}

func netBytes(n *nn.Network) []byte {
	var buf bytes.Buffer
	must.OK(persist.WriteNetwork(&buf, n)) // writing to a buffer cannot fail
	return buf.Bytes()
}

func readNet(b []byte, what string) (*nn.Network, error) {
	n, err := persist.ReadNetwork(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("dqn: checkpoint %s: %w", what, err)
	}
	return n, nil
}

func saveLearner(l learner) (learnerState, error) {
	switch v := l.(type) {
	case *plainLearner:
		return learnerState{Kind: "plain", Q: netBytes(v.q)}, nil
	case *netLearner:
		s := learnerState{Kind: "net", Trunk: netBytes(v.trunk), Head: netBytes(v.head), Noisy: v.noisy, Support: slices.Clone(v.shape.support)}
		if v.noisy {
			s.SigW, s.SigB = slices.Clone(v.sigW), slices.Clone(v.sigB)
			s.EpsIn, s.EpsOut = slices.Clone(v.epsIn), slices.Clone(v.epsOut)
			if v.sigOpt != nil { // a target network does not train the noise, so it has none
				b, err := nn.MarshalOptimizer(v.sigOpt)
				must.OK(err) // every optimizer of a run can be stored
				s.SigOpt = b
			}
		}
		return s, nil
	}
	return learnerState{}, fmt.Errorf("dqn: cannot checkpoint a learner of type %T", l)
}

// restoreLearner builds the learner stored in s for cfg. The random source only
// feeds the construction, which is then overwritten by the stored networks.
func restoreLearner(cfg Config, inputs, actions int, s learnerState) (learner, error) {
	if (s.Kind == "net") != cfg.variant() {
		return nil, fmt.Errorf("dqn: checkpoint learner is %q but the config builds the other kind; resume with the config the run was started with", s.Kind)
	}
	switch s.Kind {
	case "plain":
		q, err := readNet(s.Q, "network")
		if err != nil {
			return nil, err
		}
		return &plainLearner{q: q, pred: infer.NewCache()}, nil
	case "net":
		if s.Noisy != cfg.Noisy {
			return nil, errors.New("dqn: checkpoint and config disagree on Noisy")
		}
		l, err := newNetLearner(cfg, inputs, actions, rand.New(rand.NewPCG(0, 0)))
		if err != nil {
			return nil, err
		}
		if l.trunk, err = readNet(s.Trunk, "trunk"); err != nil {
			return nil, err
		}
		if l.head, err = readNet(s.Head, "head"); err != nil {
			return nil, err
		}
		if !slices.Equal(s.Support, l.shape.support) {
			return nil, errors.New("dqn: checkpoint and config disagree on the categorical support (Atoms, VMin, VMax)")
		}
		if out := l.head.Layers[len(l.head.Layers)-1].Outputs; out != l.shape.raw {
			return nil, fmt.Errorf("dqn: checkpoint head has %d outputs, the config needs %d", out, l.shape.raw)
		}
		if l.noisy {
			if len(s.SigW) != len(l.sigW) || len(s.SigB) != len(l.sigB) || len(s.EpsIn) != len(l.epsIn) || len(s.EpsOut) != len(l.epsOut) {
				return nil, errors.New("dqn: checkpoint noise has the wrong size for the config")
			}
			l.sigW, l.sigB = slices.Clone(s.SigW), slices.Clone(s.SigB)
			l.epsIn, l.epsOut = slices.Clone(s.EpsIn), slices.Clone(s.EpsOut)
			if len(s.SigOpt) > 0 {
				if l.sigOpt, err = nn.UnmarshalOptimizer(s.SigOpt); err != nil {
					return nil, fmt.Errorf("dqn: checkpoint noise optimizer: %w", err)
				}
			}
		}
		return l, nil
	}
	return nil, fmt.Errorf("dqn: checkpoint learner kind %q is unknown", s.Kind)
}

// replayState is the stored form of the replay buffer.
type replayState struct {
	Prioritized bool                    `json:"prioritized"`
	Log         *transition.LogState    `json:"log,omitempty"`
	Ring        []transition.Transition `json:"ring,omitempty"`
	Priorities  []float64               `json:"priorities,omitempty"`
	Next        int                     `json:"next,omitempty"`
	Count       int                     `json:"count,omitempty"`
	Alpha       float64                 `json:"alpha,omitempty"`
	MaxPrio     float64                 `json:"max_priority,omitempty"`
}

func saveReplay(r *replay) (replayState, error) {
	if r.log != nil {
		ls := r.log.State()
		return replayState{Log: &ls}, nil
	}
	pr := make([]float64, len(r.ring))
	for i := range pr {
		pr[i] = r.tree.Get(i)
	}
	return replayState{Prioritized: true, Ring: slices.Clone(r.ring), Priorities: pr,
		Next: r.next, Count: r.count, Alpha: r.alpha, MaxPrio: r.maxPrio}, nil
}

func restoreReplay(cfg Config, s replayState) (*replay, error) {
	r, err := newReplay(cfg.BufferSize, cfg.Prioritized, cfg.PriorityAlpha)
	must.OK(err) // the config was checked: the buffer size and alpha are valid
	if s.Prioritized != cfg.Prioritized {
		return nil, errors.New("dqn: checkpoint and config disagree on Prioritized")
	}
	if !s.Prioritized {
		if s.Log == nil {
			return nil, errors.New("dqn: checkpoint has no replay log")
		}
		l, err := transition.RestoreLog(*s.Log)
		if err != nil {
			return nil, fmt.Errorf("dqn: checkpoint replay: %w", err)
		}
		if l.Capacity() != cfg.BufferSize {
			return nil, fmt.Errorf("dqn: checkpoint replay holds %d transitions, the config %d", l.Capacity(), cfg.BufferSize)
		}
		r.log = l
		return r, nil
	}
	if len(s.Ring) != len(r.ring) || len(s.Priorities) != len(r.ring) {
		return nil, fmt.Errorf("dqn: checkpoint replay has %d slots, the config %d", len(s.Ring), len(r.ring))
	}
	if s.Next < 0 || s.Next >= len(r.ring) || s.Count < 0 || s.Count > len(r.ring) {
		return nil, errors.New("dqn: checkpoint replay position or count is outside the buffer")
	}
	copy(r.ring, s.Ring)
	for i, p := range s.Priorities {
		if err := r.tree.Set(i, p); err != nil {
			return nil, fmt.Errorf("dqn: checkpoint replay priority %d: %w", i, err)
		}
	}
	r.next, r.count, r.alpha, r.maxPrio = s.Next, s.Count, s.Alpha, s.MaxPrio
	return r, nil
}

func marshalSource(src *rand.PCG) ([]byte, error) {
	return src.MarshalBinary()
}

func restoreSource(src *rand.PCG, b []byte, what string) error {
	if err := src.UnmarshalBinary(b); err != nil {
		return fmt.Errorf("dqn: checkpoint %s random source: %w", what, err)
	}
	return nil
}

// runState is what a run holds between steps; a checkpoint saves it.
type runState struct {
	obs           []float64
	q, target     learner
	buffer        *replay
	step          nn.Step
	res           *Result
	best          learner
	bestScore     float64
	episodeReturn float64
	window        []pending
	episodeLog    []transition.Transition
	envSrc        *rand.PCG
	netSrc        *rand.PCG
	exploreSrc    *rand.PCG
	batchSrc      *rand.PCG
	netRng        *rand.Rand // the network source as a generator, used by the optimizer step
	e             env.Env
}

// checkpoint copies the run state into a Checkpoint.
func (s runState) checkpoint() (*Checkpoint, error) {
	q, err := saveLearner(s.q)
	if err != nil {
		return nil, err
	}
	target, err := saveLearner(s.target)
	if err != nil {
		return nil, err
	}
	c := &Checkpoint{
		Steps: s.res.Steps, Updates: s.res.Updates,
		Obs:           slices.Clone(s.obs),
		EpisodeReturn: s.episodeReturn,
		Returns:       slices.Clone(s.res.Returns),
		EpisodeLog:    slices.Clone(s.episodeLog),
		Q:             q, Target: target,
	}
	for _, p := range s.window {
		c.Window = append(c.Window, pendingState{State: slices.Clone(p.state), Action: p.action, Reward: p.reward})
	}
	if s.best != nil {
		b, err := saveLearner(s.best)
		if err != nil {
			return nil, err
		}
		c.Best, c.BestScore = &b, s.bestScore
	}
	c.BestStep = s.res.BestStep
	c.Optimizer, err = nn.MarshalOptimizer(s.step.Optimizer)
	must.OK(err) // every optimizer of a run can be stored
	if c.Replay, err = saveReplay(s.buffer); err != nil {
		return nil, err
	}
	for _, src := range []struct {
		dst *[]byte
		s   *rand.PCG
	}{{&c.EnvRng, s.envSrc}, {&c.NetRng, s.netSrc}, {&c.ExploreRng, s.exploreSrc}, {&c.BatchRng, s.batchSrc}} {
		*src.dst, err = marshalSource(src.s)
		must.OK(err) // a PCG always marshals
	}
	c.Env, err = env.SnapshotOf(s.e)
	if errors.Is(err, errors.ErrUnsupported) {
		c.Env, err = nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("dqn: checkpoint environment: %w", err)
	}
	return c, nil
}

// restore rebuilds the run state of c for cfg; the random sources are set in
// place. A nil observation means the environment must start a new episode.
func (c *Checkpoint) restore(e env.Env, cfg Config, actions int, s runState) (runState, error) {
	if err := restoreSource(s.envSrc, c.EnvRng, "environment"); err != nil {
		return runState{}, err
	}
	if err := restoreSource(s.netSrc, c.NetRng, "network"); err != nil {
		return runState{}, err
	}
	if err := restoreSource(s.exploreSrc, c.ExploreRng, "exploration"); err != nil {
		return runState{}, err
	}
	if err := restoreSource(s.batchSrc, c.BatchRng, "batch"); err != nil {
		return runState{}, err
	}
	if d := e.ObservationSpace().Dim(); len(c.Obs) != d {
		return runState{}, fmt.Errorf("dqn: checkpoint observation has %d elements, the environment has %d", len(c.Obs), d)
	}
	inputs := len(c.Obs)
	q, err := restoreLearner(cfg, inputs, actions, c.Q)
	if err != nil {
		return runState{}, err
	}
	target, err := restoreLearner(cfg, inputs, actions, c.Target)
	if err != nil {
		return runState{}, err
	}
	buffer, err := restoreReplay(cfg, c.Replay)
	if err != nil {
		return runState{}, err
	}
	opt, err := nn.UnmarshalOptimizer(c.Optimizer)
	if err != nil {
		return runState{}, fmt.Errorf("dqn: checkpoint optimizer: %w", err)
	}
	out := runState{
		q: q, target: target, buffer: buffer,
		step:      nn.Step{Optimizer: opt, LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: s.netRng},
		res:       &Result{Steps: c.Steps, Updates: c.Updates, Returns: slices.Clone(c.Returns)},
		bestScore: math.Inf(-1), episodeReturn: c.EpisodeReturn,
		episodeLog: slices.Clone(c.EpisodeLog),
		envSrc:     s.envSrc, netSrc: s.netSrc, exploreSrc: s.exploreSrc, batchSrc: s.batchSrc, netRng: s.netRng, e: e,
	}
	for _, p := range c.Window {
		out.window = append(out.window, pending{state: slices.Clone(p.State), action: p.Action, reward: p.Reward})
	}
	if c.Best != nil {
		if out.best, err = restoreLearner(cfg, inputs, actions, *c.Best); err != nil {
			return runState{}, err
		}
		out.bestScore = c.BestScore
		out.res.BestScore, out.res.BestStep = c.BestScore, c.BestStep
	}
	if c.Env != nil {
		if err := env.RestoreOf(e, c.Env); err != nil {
			return runState{}, fmt.Errorf("dqn: checkpoint environment: %w", err)
		}
		out.obs = slices.Clone(c.Obs)
	}
	return out, nil
}
