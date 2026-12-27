package offline

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

// checkpointVersion is the version of the checkpoint format.
const checkpointVersion = 1

// Checkpoint is the state of an offline run after a gradient step: the
// networks, their optimizer states, the random source of the minibatches, the
// step count and the learner's running values. The log is not part of it; a
// run resumes on the same log. The Resume function of the learner that wrote it
// continues the run and gives the same result as a run that was never
// interrupted.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadCheckpoint to store it.
type Checkpoint struct {
	Version int `json:"version"`
	// Kind names the learner that wrote the checkpoint, such as "cql".
	Kind string `json:"kind"`
	// Steps is the number of gradient steps done.
	Steps int `json:"steps"`
	// Networks are the networks of the learner in a fixed order, in the
	// gopher-learn format.
	Networks [][]byte `json:"networks"`
	// Optimizers are the optimizer states of the networks that are trained.
	Optimizers [][]byte `json:"optimizers"`
	// Values are running values of the learner, such as MARWIL's average of the
	// squared advantages; null stands for a value not set yet.
	Values []value `json:"values,omitempty"`
	// Rng is the state of the random source of the minibatches.
	Rng []byte `json:"rng"`
}

// value is a float64 whose NaN is stored as null, which JSON can hold.
type value float64

func (v value) MarshalJSON() ([]byte, error) {
	if math.IsNaN(float64(v)) {
		return []byte("null"), nil
	}
	return json.Marshal(float64(v))
}

func (v *value) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		*v = value(math.NaN())
		return nil
	}
	var f float64
	if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	*v = value(f)
	return nil
}

// Write stores the checkpoint as JSON.
func (c *Checkpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadCheckpoint reads a checkpoint written by [Checkpoint.Write]. The networks
// and optimizer states are checked when the run resumes.
func ReadCheckpoint(r io.Reader) (*Checkpoint, error) {
	var c Checkpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("offline: read checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("offline: checkpoint version %d, this version reads %d", c.Version, checkpointVersion)
	}
	if c.Kind == "" || c.Steps < 1 {
		return nil, fmt.Errorf("offline: checkpoint of kind %q after %d steps; a checkpoint names its learner and follows a step", c.Kind, c.Steps)
	}
	return &c, nil
}

// session runs the gradient steps of one learner: it reports progress, takes
// the checkpoints and, on a resume, restores the state of the run.
type session struct {
	kind     string
	total    int
	progress func(Iteration)
	every    int
	sink     func(*Checkpoint) error
	src      *rand.PCG
	nets     []*nn.Network
	steps    []*nn.Step
	values   []*float64
	start    int
	err      error // the error of a checkpoint; the run returns it
}

// newSession returns the session of a learner with the given networks, the
// steps of the networks it trains and its running values. With from it
// restores them in place, and the session starts after the checkpoint's step.
func newSession(kind string, total int, progress func(Iteration), every int, sink func(*Checkpoint) error,
	src *rand.PCG, from *Checkpoint, nets []*nn.Network, steps []*nn.Step, values []*float64) (*session, error) {
	s := &session{kind: kind, total: total, progress: progress, every: every, sink: sink,
		src: src, nets: nets, steps: steps, values: values}
	if from == nil {
		return s, nil
	}
	if err := s.restore(from); err != nil {
		return nil, err
	}
	s.start = from.Steps
	return s, nil
}

// restore sets the networks, the optimizers, the running values and the random
// source to those of c.
func (s *session) restore(c *Checkpoint) error {
	switch {
	case c.Kind != s.kind:
		return fmt.Errorf("offline: the checkpoint is of %q, the run is %q", c.Kind, s.kind)
	case c.Steps < 1 || c.Steps > s.total:
		return fmt.Errorf("offline: checkpoint after %d steps, the run has %d", c.Steps, s.total)
	case len(c.Networks) != len(s.nets) || len(c.Optimizers) != len(s.steps) || len(c.Values) != len(s.values):
		return fmt.Errorf("offline: checkpoint with %d networks, %d optimizers and %d values, the run has %d, %d and %d",
			len(c.Networks), len(c.Optimizers), len(c.Values), len(s.nets), len(s.steps), len(s.values))
	}
	for i, b := range c.Networks {
		n, err := persist.ReadNetwork(bytes.NewReader(b))
		if err != nil {
			return fmt.Errorf("offline: checkpoint network %d: %w", i, err)
		}
		if err := copyInto(s.nets[i], n); err != nil {
			return fmt.Errorf("offline: checkpoint network %d: %w", i, err)
		}
	}
	for i, b := range c.Optimizers {
		o, err := nn.UnmarshalOptimizer(b)
		if err != nil {
			return fmt.Errorf("offline: checkpoint optimizer %d: %w", i, err)
		}
		s.steps[i].Optimizer = o
	}
	for i, v := range c.Values {
		*s.values[i] = float64(v)
	}
	if err := s.src.UnmarshalBinary(c.Rng); err != nil {
		return fmt.Errorf("offline: checkpoint random source: %w", err)
	}
	return nil
}

// copyInto copies the parameters of src into dst, which must have its shape.
func copyInto(dst, src *nn.Network) error {
	if len(dst.Layers) != len(src.Layers) {
		return errors.New("another number of layers than the configuration's")
	}
	for i, l := range dst.Layers {
		m := src.Layers[i]
		if l.Inputs != m.Inputs || l.Outputs != m.Outputs || l.Activation != m.Activation || l.Norm != m.Norm ||
			len(l.Weights) != len(m.Weights) || len(l.Biases) != len(m.Biases) || len(l.Gain) != len(m.Gain) || len(l.Shift) != len(m.Shift) {
			return fmt.Errorf("layer %d has another shape than the configuration's", i)
		}
		copy(l.Weights, m.Weights)
		copy(l.Biases, m.Biases)
		copy(l.Gain, m.Gain)
		copy(l.Shift, m.Shift)
	}
	return nil
}

// each yields the step indexes from the start to total−1, reports progress after
// every ReportEvery steps and after the last, and takes a checkpoint after every
// `every` steps. A checkpoint that fails ends the loop; err holds its error.
func (s *session) each() iter.Seq[int] {
	return func(yield func(int) bool) {
		for i := s.start; i < s.total; i++ {
			if !yield(i) {
				return
			}
			done := i + 1
			if s.progress != nil && (done%ReportEvery == 0 || done == s.total) {
				s.progress(Iteration{Steps: done, TotalSteps: s.total})
			}
			if s.every > 0 && done%s.every == 0 {
				if s.err = s.sink(s.checkpoint(done)); s.err != nil {
					return
				}
			}
		}
	}
}

// checkpoint copies the state of the run after done steps.
func (s *session) checkpoint(done int) *Checkpoint {
	c := &Checkpoint{Version: checkpointVersion, Kind: s.kind, Steps: done}
	for _, n := range s.nets {
		var buf bytes.Buffer
		// Writing a valid network to a buffer does not fail.
		_ = persist.WriteNetwork(&buf, n)
		c.Networks = append(c.Networks, buf.Bytes())
	}
	for _, st := range s.steps {
		// The optimizers of this package are built-in ones, which marshal.
		b, _ := nn.MarshalOptimizer(st.Optimizer)
		c.Optimizers = append(c.Optimizers, b)
	}
	for _, v := range s.values {
		c.Values = append(c.Values, value(*v))
	}
	// A PCG always marshals.
	c.Rng, _ = s.src.MarshalBinary()
	return c
}

// checkCheckpoints refuses a negative CheckpointEvery and one without a sink.
func checkCheckpoints(every int, sink func(*Checkpoint) error) error {
	if every < 0 {
		return errors.New("offline: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if every > 0 && sink == nil {
		return errors.New("offline: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	return nil
}
