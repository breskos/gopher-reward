// Package recurrent trains recurrent policies: a gated recurrent unit (GRU) or a
// long short-term memory (LSTM) reads the observations of an episode one by one,
// so the policy can remember what it saw earlier. Train runs PPO with clipping and
// generalized advantage estimation over whole episodes, back-propagated through
// time. It is written for the policies of this library, with discrete actions; it
// is not a general deep-learning library.
package recurrent

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// GRU is a gated recurrent unit with an output layer. For an input x and the
// previous hidden state h:
//
//	z = σ(Wz·x + Uz·h + bz)        update gate
//	r = σ(Wr·x + Ur·h + br)        reset gate
//	c = tanh(Wh·x + Uh·(r⊙h) + bh) candidate
//	h' = (1 − z)⊙h + z⊙c
//
// and the output is Wo·h' + bo.
type GRU struct {
	In, Hidden, Out        int
	Wz, Uz, Wr, Ur, Wh, Uh []float64 // Hidden×In and Hidden×Hidden, row-major
	Bz, Br, Bh             []float64 // Hidden
	Wo                     []float64 // Out×Hidden
	Bo                     []float64 // Out
}

// NewGRU returns a GRU with the weights drawn uniformly from ±1/√Hidden, which
// keeps the gates in their linear range at the start.
func NewGRU(in, hidden, out int, rng *rand.Rand) (*GRU, error) {
	if in < 1 || hidden < 1 || out < 1 {
		return nil, errors.New("recurrent: sizes must be positive; the input, the hidden state and the output need at least one value")
	}
	g := &GRU{In: in, Hidden: hidden, Out: out}
	g.Wz, g.Wr, g.Wh = make([]float64, hidden*in), make([]float64, hidden*in), make([]float64, hidden*in)
	g.Uz, g.Ur, g.Uh = make([]float64, hidden*hidden), make([]float64, hidden*hidden), make([]float64, hidden*hidden)
	g.Bz, g.Br, g.Bh = make([]float64, hidden), make([]float64, hidden), make([]float64, hidden)
	g.Wo, g.Bo = make([]float64, out*hidden), make([]float64, out)
	scale := 1 / math.Sqrt(float64(hidden))
	for _, t := range g.tensors() {
		for i := range *t {
			(*t)[i] = (2*rng.Float64() - 1) * scale
		}
	}
	return g, nil
}

// tensors lists the parameters in a fixed order; the gradients and the Adam
// state use the same order.
func (g *GRU) tensors() []*[]float64 {
	return []*[]float64{&g.Wz, &g.Uz, &g.Wr, &g.Ur, &g.Wh, &g.Uh, &g.Bz, &g.Br, &g.Bh, &g.Wo, &g.Bo}
}

// zeros returns a GRU of the same shape with all parameters zero, for gradients.
func (g *GRU) zeros() *GRU {
	z := &GRU{In: g.In, Hidden: g.Hidden, Out: g.Out}
	dst := z.tensors()
	for i, t := range g.tensors() {
		*dst[i] = make([]float64, len(*t))
	}
	return z
}

// Clone returns a deep copy.
func (g *GRU) Clone() *GRU {
	c := g.zeros()
	dst := c.tensors()
	for i, t := range g.tensors() {
		copy(*dst[i], *t)
	}
	return c
}

// State is the hidden state of a GRU between two steps.
type State []float64

// NewState returns the zero state, the start of an episode.
func (g *GRU) NewState() State { return make(State, g.Hidden) }

// Step advances the state by one observation and returns the output and the new
// state. It does not keep the intermediate values; training uses Forward.
func (g *GRU) Step(s State, x []float64) ([]float64, State, error) {
	if len(x) != g.In || len(s) != g.Hidden {
		return nil, nil, fmt.Errorf("recurrent: input %d and state %d, want %d and %d; pass the observation size and the state the cell returned", len(x), len(s), g.In, g.Hidden)
	}
	c := g.cell(x, s)
	return g.output(c.h), c.h, nil
}

// cache holds what the backward pass needs of one step.
type cache struct {
	x, hPrev, z, r, c, h []float64
}

// cell computes one step and returns its intermediate values.
func (g *GRU) cell(x, hPrev []float64) cache {
	H := g.Hidden
	c := cache{
		x: x, hPrev: hPrev,
		z: make([]float64, H), r: make([]float64, H),
		c: make([]float64, H), h: make([]float64, H),
	}
	g.cellInto(c, x, hPrev)
	return c
}

// cellInto computes one step into the slices of c, which must hold Hidden values
// each. The episode's forward pass gives every step a window of one buffer.
func (g *GRU) cellInto(c cache, x, hPrev []float64) {
	H, I := g.Hidden, g.In
	for i := range H {
		az := g.Bz[i]
		ar := g.Br[i]
		for j := range I {
			az += g.Wz[i*I+j] * x[j]
			ar += g.Wr[i*I+j] * x[j]
		}
		for j := range H {
			az += g.Uz[i*H+j] * hPrev[j]
			ar += g.Ur[i*H+j] * hPrev[j]
		}
		c.z[i] = sigmoid(az)
		c.r[i] = sigmoid(ar)
	}
	for i := range H {
		ah := g.Bh[i]
		for j := range I {
			ah += g.Wh[i*I+j] * x[j]
		}
		for j := range H {
			ah += g.Uh[i*H+j] * c.r[j] * hPrev[j]
		}
		c.c[i] = math.Tanh(ah)
		c.h[i] = (1-c.z[i])*hPrev[i] + c.z[i]*c.c[i]
	}
}

func (g *GRU) output(h []float64) []float64 {
	y := make([]float64, g.Out)
	for i := range g.Out {
		v := g.Bo[i]
		for j := range g.Hidden {
			v += g.Wo[i*g.Hidden+j] * h[j]
		}
		y[i] = v
	}
	return y
}

// Forward runs the GRU over the observations of one episode from the zero
// state and keeps what BPTT needs.
func (g *GRU) Forward(xs [][]float64) (*Trace, error) { return g.forwardFrom(nil, xs) }

// forwardFrom is Forward from the state s; nil is the zero state. No gradient
// flows into s.
func (g *GRU) forwardFrom(s State, xs [][]float64) (*Trace, error) {
	H := g.Hidden
	steps := make([]cache, len(xs))
	out := make([][]float64, len(xs))
	h := make([]float64, H)
	if s != nil {
		if len(s) != H {
			return nil, fmt.Errorf("recurrent: start state has %d values, want %d", len(s), H)
		}
		copy(h, s)
	}
	// One buffer holds the gates and states of every step: z, r, c, h in turn.
	buf := make([]float64, len(xs)*4*H)
	for k, x := range xs {
		if len(x) != g.In {
			return nil, fmt.Errorf("recurrent: observation %d has %d values, want %d; the cell was built for another observation size", k, len(x), g.In)
		}
		w := buf[k*4*H : (k+1)*4*H]
		c := cache{x: x, hPrev: h, z: w[:H], r: w[H : 2*H], c: w[2*H : 3*H], h: w[3*H:]}
		g.cellInto(c, x, h)
		steps[k] = c
		out[k] = g.output(c.h)
		h = c.h
	}
	return &Trace{Output: out, back: func(dOut [][]float64, grads any) error {
		gr, ok := grads.(*GRU)
		if !ok {
			return fmt.Errorf("recurrent: gradients of type %T for a GRU", grads)
		}
		return g.backward(steps, dOut, gr)
	}}, nil
}

// backward is the BPTT pass of the GRU over the steps of one episode.
func (g *GRU) backward(steps []cache, dOut [][]float64, grads *GRU) error {
	if len(dOut) != len(steps) {
		return fmt.Errorf("recurrent: %d output gradients for %d steps", len(dOut), len(steps))
	}
	H, I, O := g.Hidden, g.In, g.Out
	dh := make([]float64, H) // gradient flowing into h_t from step t+1
	dPrev := make([]float64, H)
	dr := make([]float64, H)
	for k := len(steps) - 1; k >= 0; k-- {
		c := steps[k]
		// Output layer: y = Wo·h + bo.
		for i := range O {
			d := dOut[k][i]
			grads.Bo[i] += d
			for j := range H {
				grads.Wo[i*H+j] += d * c.h[j]
				dh[j] += d * g.Wo[i*H+j]
			}
		}
		clear(dPrev)
		clear(dr)
		for i := range H {
			dhi := dh[i]
			// h = (1−z)·hPrev + z·c
			dc := dhi * c.z[i]
			dz := dhi * (c.c[i] - c.hPrev[i])
			dPrev[i] += dhi * (1 - c.z[i])
			// c = tanh(a)
			da := dc * (1 - c.c[i]*c.c[i])
			grads.Bh[i] += da
			for j := range I {
				grads.Wh[i*I+j] += da * c.x[j]
			}
			for j := range H {
				grads.Uh[i*H+j] += da * c.r[j] * c.hPrev[j]
				// a depends on r⊙hPrev through Uh.
				d := da * g.Uh[i*H+j]
				dr[j] += d * c.hPrev[j]
				dPrev[j] += d * c.r[j]
			}
			// z = σ(az)
			daz := dz * c.z[i] * (1 - c.z[i])
			grads.Bz[i] += daz
			for j := range I {
				grads.Wz[i*I+j] += daz * c.x[j]
			}
			for j := range H {
				grads.Uz[i*H+j] += daz * c.hPrev[j]
				dPrev[j] += daz * g.Uz[i*H+j]
			}
		}
		// r = σ(ar), with dr accumulated above.
		for i := range H {
			dar := dr[i] * c.r[i] * (1 - c.r[i])
			grads.Br[i] += dar
			for j := range I {
				grads.Wr[i*I+j] += dar * c.x[j]
			}
			for j := range H {
				grads.Ur[i*H+j] += dar * c.hPrev[j]
				dPrev[j] += dar * g.Ur[i*H+j]
			}
		}
		dh, dPrev = dPrev, dh
	}
	return nil
}

// Interface methods used by the training code.

func (g *GRU) outputSize() int { return g.Out }
func (g *GRU) inputs() int     { return g.In }
func (g *GRU) stateSize() int  { return g.Hidden }
func (g *GRU) newState() State { return g.NewState() }
func (g *GRU) newGrads() cell  { return g.zeros() }
func (g *GRU) step(s State, x []float64) ([]float64, State, error) {
	return g.Step(s, x)
}
func (g *GRU) forward(xs [][]float64) (*Trace, error) { return g.Forward(xs) }

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}
