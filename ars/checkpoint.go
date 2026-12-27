package ars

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
)

// checkpointVersion is the version of the checkpoint format.
const checkpointVersion = 1

// Checkpoint is the state of a run after an update: the policy, the running
// statistics of the observations, the random source of the directions and the
// counters. Resume continues the run from it. The environments need no state:
// every episode starts from a reset drawn from the seed and the iteration.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it.
type Checkpoint struct {
	Version int `json:"version"`
	// Iterations is the number of updates the run had completed.
	Iterations int `json:"iterations"`
	// Steps is the number of environment steps the run had taken.
	Steps int `json:"steps"`
	// Actor is the policy network, in the gopher-learn format.
	Actor []byte `json:"actor"`
	// Count, Sum and SumSq are the running sums of the observations.
	Count float64   `json:"count"`
	Sum   []float64 `json:"sum"`
	SumSq []float64 `json:"sum_sq"`
	// Rng is the state of the random source of the directions.
	Rng []byte `json:"rng"`
}

// newCheckpoint copies the state of a run after update iter.
func newCheckpoint(iter, steps int, net *nn.Network, s *stats, src *rand.PCG) *Checkpoint {
	var buf bytes.Buffer
	// Writing a valid network to a buffer does not fail.
	_ = persist.WriteNetwork(&buf, net)
	c := &Checkpoint{
		Version: checkpointVersion, Iterations: iter, Steps: steps, Actor: buf.Bytes(),
		Count: s.count, Sum: slices.Clone(s.sum), SumSq: slices.Clone(s.sumSq),
	}
	// A PCG always marshals.
	c.Rng, _ = src.MarshalBinary()
	return c
}

// Write stores the checkpoint as JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadCheckpoint reads a checkpoint written by [Checkpoint.Write] and checks the
// fields it can check without the configuration.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var c Checkpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("ars: read checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("ars: checkpoint version %d, this version reads %d", c.Version, checkpointVersion)
	}
	if err := c.check(); err != nil {
		return nil, err
	}
	return &c, nil
}

// check refuses counters and statistics that no run writes.
func (c *Checkpoint) check() error {
	switch {
	case c.Iterations < 1 || c.Steps < 0:
		return fmt.Errorf("ars: checkpoint after %d updates and %d steps; both must be positive", c.Iterations, c.Steps)
	case len(c.Sum) == 0 || len(c.Sum) != len(c.SumSq):
		return fmt.Errorf("ars: checkpoint statistics of %d and %d values", len(c.Sum), len(c.SumSq))
	case !(c.Count >= 0) || math.IsInf(c.Count, 0):
		return fmt.Errorf("ars: checkpoint observation count %v", c.Count)
	}
	for j := range c.Sum {
		if math.IsNaN(c.Sum[j]) || math.IsInf(c.Sum[j], 0) || !(c.SumSq[j] >= 0) || math.IsInf(c.SumSq[j], 0) {
			return errors.New("ars: checkpoint statistics are not finite")
		}
	}
	return nil
}

// restore checks the checkpoint against the run and returns its policy and
// statistics. like is a network of the configured shape; the random source is
// set in place.
func (c *Checkpoint) restore(like *nn.Network, obsDim, outDim int, cfg Config, src *rand.PCG) (*nn.Network, *stats, error) {
	if err := c.check(); err != nil {
		return nil, nil, err
	}
	if c.Iterations > cfg.Iterations {
		return nil, nil, fmt.Errorf("ars: checkpoint after %d updates, the config runs %d", c.Iterations, cfg.Iterations)
	}
	if len(c.Sum) != obsDim {
		return nil, nil, fmt.Errorf("ars: checkpoint statistics of %d values, the environment observes %d", len(c.Sum), obsDim)
	}
	net, err := persist.ReadNetwork(bytes.NewReader(c.Actor))
	if err != nil {
		return nil, nil, fmt.Errorf("ars: checkpoint policy: %w", err)
	}
	if !sameShape(net, like) {
		return nil, nil, fmt.Errorf("ars: checkpoint policy has another shape than the config's (%d inputs, %d outputs, hidden %v)", obsDim, outDim, cfg.Hidden)
	}
	if err := src.UnmarshalBinary(c.Rng); err != nil {
		return nil, nil, fmt.Errorf("ars: checkpoint random source: %w", err)
	}
	s := newStats(obsDim)
	s.count = c.Count
	copy(s.sum, c.Sum)
	copy(s.sumSq, c.SumSq)
	return net, s, nil
}

// sameShape reports whether two networks have the same layers and activations.
func sameShape(a, b *nn.Network) bool {
	if len(a.Layers) != len(b.Layers) {
		return false
	}
	for i, l := range a.Layers {
		m := b.Layers[i]
		if l.Inputs != m.Inputs || l.Outputs != m.Outputs || l.Activation != m.Activation || len(l.Weights) != len(m.Weights) || len(l.Biases) != len(m.Biases) {
			return false
		}
	}
	return true
}
