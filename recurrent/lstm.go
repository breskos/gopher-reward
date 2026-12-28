package recurrent

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
)

// LSTM is a long short-term memory layer with an output layer. For an input x
// and the previous hidden state h and cell state c:
//
//	i = σ(Xi·x + Hi·h + bi)    input gate
//	f = σ(Xf·x + Hf·h + bf)    forget gate
//	o = σ(Xo·x + Ho·h + bo)    output gate
//	g = tanh(Xg·x + Hg·h + bg) candidate
//	c' = f⊙c + i⊙g
//	h' = o⊙tanh(c')
//
// and the output is Wy·h' + by. The state holds h followed by c.
type LSTM struct {
	In, Hidden, Out int
	Xi, Xf, Xo, Xg  []float64 // Hidden×In, row-major
	Hi, Hf, Ho, Hg  []float64 // Hidden×Hidden
	Bi, Bf, Bo, Bg  []float64 // Hidden; the forget bias starts at 1
	Wy              []float64 // Out×Hidden
	By              []float64 // Out
}

// NewLSTM returns an LSTM with weights drawn uniformly from ±1/√Hidden and the
// forget-gate bias set to 1, so that the cell remembers by default.
func NewLSTM(in, hidden, out int, rng *rand.Rand) (*LSTM, error) {
	if in < 1 || hidden < 1 || out < 1 {
		return nil, errors.New("recurrent: sizes must be positive; the input, the hidden state and the output need at least one value")
	}
	l := &LSTM{In: in, Hidden: hidden, Out: out}
	l.Xi, l.Xf, l.Xo, l.Xg = make([]float64, hidden*in), make([]float64, hidden*in), make([]float64, hidden*in), make([]float64, hidden*in)
	l.Hi, l.Hf, l.Ho, l.Hg = make([]float64, hidden*hidden), make([]float64, hidden*hidden), make([]float64, hidden*hidden), make([]float64, hidden*hidden)
	l.Bi, l.Bf, l.Bo, l.Bg = make([]float64, hidden), make([]float64, hidden), make([]float64, hidden), make([]float64, hidden)
	l.Wy, l.By = make([]float64, out*hidden), make([]float64, out)
	scale := 1 / math.Sqrt(float64(hidden))
	for _, t := range l.tensors() {
		for i := range *t {
			(*t)[i] = (2*rng.Float64() - 1) * scale
		}
	}
	for i := range l.Bf {
		l.Bf[i] = 1
	}
	return l, nil
}

// tensors lists the parameters in a fixed order, shared by gradients and Adam.
func (l *LSTM) tensors() []*[]float64 {
	return []*[]float64{&l.Xi, &l.Xf, &l.Xo, &l.Xg, &l.Hi, &l.Hf, &l.Ho, &l.Hg, &l.Bi, &l.Bf, &l.Bo, &l.Bg, &l.Wy, &l.By}
}

func (l *LSTM) zeros() *LSTM {
	z := &LSTM{In: l.In, Hidden: l.Hidden, Out: l.Out}
	dst := z.tensors()
	for i, t := range l.tensors() {
		*dst[i] = make([]float64, len(*t))
	}
	return z
}

// Clone returns a deep copy.
func (l *LSTM) Clone() *LSTM {
	c := l.zeros()
	dst := c.tensors()
	for i, t := range l.tensors() {
		copy(*dst[i], *t)
	}
	return c
}

// NewState returns the zero state: h and c, both zero.
func (l *LSTM) NewState() State { return make(State, 2*l.Hidden) }

// lcache holds what the backward pass needs of one step.
type lcache struct {
	x, hPrev, cPrev, i, f, o, g, c, tc []float64
}

func (l *LSTM) cellStep(x, hPrev, cPrev []float64) lcache {
	H := l.Hidden
	k := lcache{
		x: x, hPrev: hPrev, cPrev: cPrev,
		i: make([]float64, H), f: make([]float64, H), o: make([]float64, H), g: make([]float64, H),
		c: make([]float64, H), tc: make([]float64, H),
	}
	l.cellStepInto(k, x, hPrev, cPrev)
	return k
}

// cellStepInto computes one step into the slices of k, which must hold Hidden
// values each. The episode's forward pass gives every step a window of one buffer.
func (l *LSTM) cellStepInto(k lcache, x, hPrev, cPrev []float64) {
	H, I := l.Hidden, l.In
	for r := range H {
		ai, af, ao, ag := l.Bi[r], l.Bf[r], l.Bo[r], l.Bg[r]
		for j := range I {
			ai += l.Xi[r*I+j] * x[j]
			af += l.Xf[r*I+j] * x[j]
			ao += l.Xo[r*I+j] * x[j]
			ag += l.Xg[r*I+j] * x[j]
		}
		for j := range H {
			ai += l.Hi[r*H+j] * hPrev[j]
			af += l.Hf[r*H+j] * hPrev[j]
			ao += l.Ho[r*H+j] * hPrev[j]
			ag += l.Hg[r*H+j] * hPrev[j]
		}
		k.i[r], k.f[r], k.o[r], k.g[r] = sigmoid(ai), sigmoid(af), sigmoid(ao), math.Tanh(ag)
		k.c[r] = k.f[r]*cPrev[r] + k.i[r]*k.g[r]
		k.tc[r] = math.Tanh(k.c[r])
	}
}

func (l *LSTM) output(h []float64) []float64 {
	y := make([]float64, l.Out)
	for i := range l.Out {
		v := l.By[i]
		for j := range l.Hidden {
			v += l.Wy[i*l.Hidden+j] * h[j]
		}
		y[i] = v
	}
	return y
}

// Step advances the state by one observation and returns the output and the new
// state.
func (l *LSTM) Step(s State, x []float64) ([]float64, State, error) {
	if len(x) != l.In || len(s) != 2*l.Hidden {
		return nil, nil, fmt.Errorf("recurrent: input %d and state %d, want %d and %d; pass the observation size and the state the cell returned", len(x), len(s), l.In, 2*l.Hidden)
	}
	k := l.cellStep(x, s[:l.Hidden], s[l.Hidden:])
	next := make(State, 2*l.Hidden)
	h := make([]float64, l.Hidden)
	for r := range l.Hidden {
		h[r] = k.o[r] * k.tc[r]
	}
	copy(next, h)
	copy(next[l.Hidden:], k.c)
	return l.output(h), next, nil
}

// Forward runs the LSTM over the observations of one episode from the zero state
// and keeps what BPTT needs.
func (l *LSTM) Forward(xs [][]float64) (*Trace, error) { return l.forwardFrom(nil, xs) }

// forwardFrom is Forward from the state s (the hidden state, then the cell
// state); nil is the zero state. No gradient flows into s.
func (l *LSTM) forwardFrom(s State, xs [][]float64) (*Trace, error) {
	H := l.Hidden
	if s != nil && len(s) != 2*H {
		return nil, fmt.Errorf("recurrent: start state has %d values, want %d", len(s), 2*H)
	}
	steps := make([]lcache, len(xs))
	out := make([][]float64, len(xs))
	// One buffer per episode: the gates and the cell state of every step (i, f, o,
	// g, c, tc in turn), and the hidden states that the next step reads.
	gates := make([]float64, len(xs)*6*H)
	hidden := make([]float64, len(xs)*H)
	h := make([]float64, H)
	c := make([]float64, H)
	if s != nil {
		copy(h, s[:H])
		copy(c, s[H:])
	}
	for t, x := range xs {
		if len(x) != l.In {
			return nil, fmt.Errorf("recurrent: observation %d has %d values, want %d; the cell was built for another observation size", t, len(x), l.In)
		}
		w := gates[t*6*H : (t+1)*6*H]
		k := lcache{x: x, hPrev: h, cPrev: c,
			i: w[:H], f: w[H : 2*H], o: w[2*H : 3*H], g: w[3*H : 4*H], c: w[4*H : 5*H], tc: w[5*H:]}
		l.cellStepInto(k, x, h, c)
		steps[t] = k
		hNew := hidden[t*H : (t+1)*H]
		for r := range l.Hidden {
			hNew[r] = k.o[r] * k.tc[r]
		}
		out[t] = l.output(hNew)
		h, c = hNew, k.c
	}
	return &Trace{Output: out, back: func(dOut [][]float64, grads any) error {
		gr, ok := grads.(*LSTM)
		if !ok {
			return fmt.Errorf("recurrent: gradients of type %T for an LSTM", grads)
		}
		return l.backward(steps, dOut, gr)
	}}, nil
}

// backward is the BPTT pass of the LSTM over the steps of one episode.
func (l *LSTM) backward(steps []lcache, dOut [][]float64, grads *LSTM) error {
	if len(dOut) != len(steps) {
		return fmt.Errorf("recurrent: %d output gradients for %d steps", len(dOut), len(steps))
	}
	H, I, O := l.Hidden, l.In, l.Out
	dh := make([]float64, H) // from step t+1 into h_t
	dc := make([]float64, H) // from step t+1 into c_t
	// The buffers of a step are reused by the next one; dhPrev accumulates, so it is
	// cleared, and the others are written in full.
	h := make([]float64, H)
	dhPrev, dcPrev := make([]float64, H), make([]float64, H)
	di, df, do, dg := make([]float64, H), make([]float64, H), make([]float64, H), make([]float64, H)
	gateGrads := []struct {
		d      []float64
		x, hh  []float64
		bg     []float64
		gx, gh []float64
	}{
		{di, l.Xi, l.Hi, l.Bi, grads.Xi, grads.Hi},
		{df, l.Xf, l.Hf, l.Bf, grads.Xf, grads.Hf},
		{do, l.Xo, l.Ho, l.Bo, grads.Xo, grads.Ho},
		{dg, l.Xg, l.Hg, l.Bg, grads.Xg, grads.Hg},
	}
	biasGrads := [][]float64{grads.Bi, grads.Bf, grads.Bo, grads.Bg}
	for t := len(steps) - 1; t >= 0; t-- {
		k := steps[t]
		for r := range H {
			h[r] = k.o[r] * k.tc[r]
		}
		for i := range O {
			d := dOut[t][i]
			grads.By[i] += d
			for j := range H {
				grads.Wy[i*H+j] += d * h[j]
				dh[j] += d * l.Wy[i*H+j]
			}
		}
		clear(dhPrev)
		// Pre-activation gradients of the four gates.
		for r := range H {
			dct := dc[r] + dh[r]*k.o[r]*(1-k.tc[r]*k.tc[r])
			do[r] = dh[r] * k.tc[r] * k.o[r] * (1 - k.o[r])
			di[r] = dct * k.g[r] * k.i[r] * (1 - k.i[r])
			df[r] = dct * k.cPrev[r] * k.f[r] * (1 - k.f[r])
			dg[r] = dct * k.i[r] * (1 - k.g[r]*k.g[r])
			dcPrev[r] = dct * k.f[r]
		}
		for n, gt := range gateGrads {
			for r := range H {
				d := gt.d[r]
				biasGrads[n][r] += d
				for j := range I {
					gt.gx[r*I+j] += d * k.x[j]
				}
				for j := range H {
					gt.gh[r*H+j] += d * k.hPrev[j]
					dhPrev[j] += d * gt.hh[r*H+j]
				}
			}
		}
		dh, dhPrev = dhPrev, dh
		dc, dcPrev = dcPrev, dc
	}
	return nil
}

func (l *LSTM) outputSize() int { return l.Out }
func (l *LSTM) inputs() int     { return l.In }
func (l *LSTM) stateSize() int  { return 2 * l.Hidden }
func (l *LSTM) newState() State { return l.NewState() }
func (l *LSTM) newGrads() cell  { return l.zeros() }
func (l *LSTM) step(s State, x []float64) ([]float64, State, error) {
	return l.Step(s, x)
}
func (l *LSTM) forward(xs [][]float64) (*Trace, error) { return l.Forward(xs) }
