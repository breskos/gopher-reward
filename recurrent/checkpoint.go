package recurrent

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
)

// checkpointVersion is the version of the checkpoint format of Train.
const checkpointVersion = 1

// Checkpoint is the state of a recurrent PPO run after an update: the policy
// and value networks, their optimizer states, the log standard deviations of a
// Gaussian policy with theirs, the random source and the counters. Every
// episode of a run ends before the update, and the next one starts from a
// reset drawn from the random source, so no state of the environment is
// needed: Resume continues the run as if it had not stopped.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it.
type Checkpoint struct {
	Version int `json:"version"`
	// Cell is "gru" or "lstm"; Gaussian is set for a Box action space.
	Cell     string `json:"cell"`
	Gaussian bool   `json:"gaussian,omitempty"`
	// Steps and Updates count the environment steps and the updates done.
	Steps   int       `json:"steps"`
	Updates int       `json:"updates"`
	Returns []float64 `json:"returns,omitempty"`
	// Policy and Value are the parameter tensors of the two networks.
	Policy [][]float64 `json:"policy"`
	Value  [][]float64 `json:"value"`
	// PolicyOpt and ValueOpt are the states of their Adam optimizers.
	PolicyOpt AdamState `json:"policy_optimizer"`
	ValueOpt  AdamState `json:"value_optimizer"`
	// LogStd and StdOpt are the log standard deviations of a Gaussian policy
	// and the state of their optimizer.
	LogStd []float64  `json:"log_std,omitempty"`
	StdOpt *AdamState `json:"std_optimizer,omitempty"`
	// Rng is the state of the random source of the run.
	Rng []byte `json:"rng"`
}

// AdamState is the state of an Adam optimizer: the step count and the first
// and second moments, one slice per parameter tensor.
type AdamState struct {
	T int         `json:"t"`
	M [][]float64 `json:"m"`
	V [][]float64 `json:"v"`
}

// Write stores the checkpoint as JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadCheckpoint reads a checkpoint written by [Checkpoint.Write]. The tensors
// are checked against the configuration when the run resumes.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var c Checkpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("recurrent: read checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("recurrent: checkpoint version %d, this version reads %d", c.Version, checkpointVersion)
	}
	if c.Updates < 1 || c.Steps < 1 || len(c.Returns) == 0 {
		return nil, fmt.Errorf("recurrent: checkpoint after %d updates, %d steps and %d episodes; a checkpoint follows an update", c.Updates, c.Steps, len(c.Returns))
	}
	return &c, nil
}

// adamOf copies the state of a.
func adamOf(a *adam) AdamState {
	s := AdamState{T: a.t}
	for i := range a.m {
		s.M = append(s.M, slices.Clone(a.m[i]))
		s.V = append(s.V, slices.Clone(a.v[i]))
	}
	return s
}

// restore sets a to s, which must have a's shape.
func (s AdamState) restore(a *adam, what string) error {
	if s.T < 0 || len(s.M) != len(a.m) || len(s.V) != len(a.v) {
		return fmt.Errorf("recurrent: checkpoint %s optimizer has another shape than the network", what)
	}
	for i := range a.m {
		if len(s.M[i]) != len(a.m[i]) || len(s.V[i]) != len(a.v[i]) {
			return fmt.Errorf("recurrent: checkpoint %s optimizer has another shape than the network", what)
		}
		copy(a.m[i], s.M[i])
		copy(a.v[i], s.V[i])
	}
	a.t = s.T
	return nil
}

// run is the state of a recurrent PPO run that a checkpoint saves.
type run struct {
	cell           string
	pol, val       cell
	polOpt, valOpt *adam
	logStd         []float64 // nil for discrete actions
	stdOpt         *vecAdam
	src            *rand.PCG
	res            *Result
}

// checkpoint copies the state of the run.
func (r run) checkpoint() *Checkpoint {
	c := &Checkpoint{
		Version: checkpointVersion, Cell: r.cell, Gaussian: r.logStd != nil,
		Steps: r.res.Steps, Updates: r.res.updates, Returns: slices.Clone(r.res.Returns),
		Policy: tensorsOf(r.pol), Value: tensorsOf(r.val),
		PolicyOpt: adamOf(r.polOpt), ValueOpt: adamOf(r.valOpt),
	}
	if r.logStd != nil {
		c.LogStd = slices.Clone(r.logStd)
		c.StdOpt = &AdamState{T: r.stdOpt.t, M: [][]float64{slices.Clone(r.stdOpt.m)}, V: [][]float64{slices.Clone(r.stdOpt.v)}}
	}
	// A PCG always marshals.
	c.Rng, _ = r.src.MarshalBinary()
	return c
}

// restore sets the run to the state of c; the networks are built for the
// configuration and get the stored parameters.
func (r run) restore(c *Checkpoint, cfg Config) error {
	switch {
	case c.Cell != cfg.Cell:
		return fmt.Errorf("recurrent: the checkpoint is of a %s cell, the config uses %s", c.Cell, cfg.Cell)
	case c.Gaussian != (r.logStd != nil):
		return errors.New("recurrent: the checkpoint is of another kind of action space")
	}
	if err := setShared(r.pol.tensors(), c.Policy); err != nil {
		return fmt.Errorf("recurrent: checkpoint policy: %w", err)
	}
	if err := setShared(r.val.tensors(), c.Value); err != nil {
		return fmt.Errorf("recurrent: checkpoint value: %w", err)
	}
	if err := c.PolicyOpt.restore(r.polOpt, "policy"); err != nil {
		return err
	}
	if err := c.ValueOpt.restore(r.valOpt, "value"); err != nil {
		return err
	}
	if r.logStd != nil {
		s := c.StdOpt
		if len(c.LogStd) != len(r.logStd) || s == nil || s.T < 0 || len(s.M) != 1 || len(s.V) != 1 ||
			len(s.M[0]) != len(r.logStd) || len(s.V[0]) != len(r.logStd) {
			return errors.New("recurrent: checkpoint log standard deviations have another size than the action box")
		}
		copy(r.logStd, c.LogStd)
		r.stdOpt.t = s.T
		copy(r.stdOpt.m, s.M[0])
		copy(r.stdOpt.v, s.V[0])
	}
	if err := r.src.UnmarshalBinary(c.Rng); err != nil {
		return fmt.Errorf("recurrent: checkpoint random source: %w", err)
	}
	r.res.Steps, r.res.updates = c.Steps, c.Updates
	r.res.Returns = slices.Clone(c.Returns)
	return nil
}

// after counts the update, reports it and takes a checkpoint when one is due.
func (r run) after(cfg Config, episodes int) error {
	reportIteration(cfg.Progress, r.res, episodes)
	if cfg.CheckpointEvery > 0 && r.res.updates%cfg.CheckpointEvery == 0 {
		return cfg.OnCheckpoint(r.checkpoint())
	}
	return nil
}

func tensorsOf(c cell) [][]float64 {
	var out [][]float64
	for _, t := range c.tensors() {
		out = append(out, slices.Clone(*t))
	}
	return out
}
