package recurrent

import "fmt"

// cell is a recurrent network that the training code can drive without knowing
// which gating it uses. GRU and LSTM implement it.
type cell interface {
	outputSize() int
	inputs() int
	stateSize() int
	newState() State
	step(s State, x []float64) ([]float64, State, error)
	forward(xs [][]float64) (*Trace, error)
	// forwardFrom is forward from the state s; nil is the zero state.
	forwardFrom(s State, xs [][]float64) (*Trace, error)
	newGrads() cell
	tensors() []*[]float64
}

// Trace is one episode run through a cell, kept for the backward pass. Output
// holds the network output at every step.
type Trace struct {
	Output [][]float64
	back   func(dOut [][]float64, grads any) error
}

// Backward back-propagates dOut, the loss gradient with respect to every output,
// through the episode and adds the parameter gradients to grads, which must be the
// gradients of the same kind of network and shape (see NewGradients).
func (t *Trace) Backward(dOut [][]float64, grads any) error {
	return t.back(dOut, grads)
}

// adamState is the optimizer state; see adam in train.go.

// Parameters returns the parameters as slices that share memory with the network,
// in the order of NewGradients' gradients.
func (g *GRU) Parameters() [][]float64 { return sharedParams(g.tensors()) }

// Parameters returns the parameters as slices that share memory with the network,
// in the order of NewGradients' gradients.
func (l *LSTM) Parameters() [][]float64 { return sharedParams(l.tensors()) }

func sharedParams(ts []*[]float64) [][]float64 {
	out := make([][]float64, len(ts))
	for i, t := range ts {
		out[i] = *t
	}
	return out
}

// NewGradients returns zero gradients of the same shape as the network, for
// Trace.Backward.
func (g *GRU) NewGradients() *GRU { return g.zeros() }

// NewGradients returns zero gradients of the same shape as the network, for
// Trace.Backward.
func (l *LSTM) NewGradients() *LSTM { return l.zeros() }

// SetParameters copies ps into the network's parameters, in the order of
// Parameters. It loads weights saved from another network of the same shape.
func (g *GRU) SetParameters(ps [][]float64) error { return setShared(g.tensors(), ps) }

// SetParameters copies ps into the network's parameters, in the order of
// Parameters. It loads weights saved from another network of the same shape.
func (l *LSTM) SetParameters(ps [][]float64) error { return setShared(l.tensors(), ps) }

func setShared(ts []*[]float64, ps [][]float64) error {
	if len(ps) != len(ts) {
		return fmt.Errorf("recurrent: %d parameter tensors, want %d; the parameters come from a cell of another type or size", len(ps), len(ts))
	}
	for i, t := range ts {
		if len(ps[i]) != len(*t) {
			return fmt.Errorf("recurrent: tensor %d has %d values, want %d; the parameters come from a cell of another size", i, len(ps[i]), len(*t))
		}
		copy(*t, ps[i])
	}
	return nil
}
