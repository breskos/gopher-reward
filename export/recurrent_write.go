package export

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/breskos/gopher-reward/recurrent"
)

// The recurrent networks are written with the ONNX GRU and LSTM operators, so a
// serving system runs them as it runs any ONNX model. The state is part of the
// interface: the graph takes the state as input and returns the new state, so the
// caller keeps the memory of an episode, as Step does in Go.
//
// The graph has these inputs and outputs, with the batch size symbolic:
//
//	GRU:  obs [batch, In], h [1, batch, Hidden]        → output [batch, Out], h_out [1, batch, Hidden]
//	LSTM: obs [batch, In], h, c [1, batch, Hidden]     → output [batch, Out], h_out, c_out
//
// Step is the same function as the graph: a GRU step equals the output of the
// graph on the same weights, up to float32 precision, which ONNX stores the weights in.

// WriteGRU writes the gated recurrent unit as ONNX.
func WriteGRU(w io.Writer, g *recurrent.GRU) error {
	if g == nil {
		return fmt.Errorf("export: GRU needs a GRU, got nil; pass the GRU of a trained recurrent policy")
	}
	if err := checkRecurrent("GRU", g.In, g.Hidden, g.Out,
		[][]float64{g.Wz, g.Wr, g.Wh}, [][]float64{g.Uz, g.Ur, g.Uh}, [][]float64{g.Bz, g.Br, g.Bh}, g.Wo, g.Bo); err != nil {
		return err
	}
	H, I := g.Hidden, g.In
	// ONNX's update gate is 1 − z of the recurrent package's gate, so its weights
	// and bias are negated: then h' = (1 − z)h + z·c is ONNX's H = (1 − zₒ)·ĥ + zₒ·H₋₁
	// with zₒ = 1 − z. The candidate and the reset gate need no change, and the
	// reset gate applies to the state before the recurrent product (linear_before_reset 0).
	W := concatNegated(g.Wz, g.Wr, g.Wh)
	R := concatNegated(g.Uz, g.Ur, g.Uh)
	B := make([]float64, 6*H)
	for i := range H {
		B[i] = -g.Bz[i] // Wbz
		B[H+i] = g.Br[i]
		B[2*H+i] = g.Bh[i]
		// Rbz, Rbr, Rbh stay zero.
	}
	return writeModel(w, recurrentModel{
		op: "GRU", hidden: H, in: I, out: g.Out,
		stateInputs: []string{"h"}, stateOutputs: []string{"h_out"},
		W: W, R: R, B: B, Wo: g.Wo, Bo: g.Bo,
		opInputs:  []string{"x3", "W", "R", "B", "", "h"},
		opOutputs: []string{"", "h_out"},
	})
}

// WriteLSTM writes the long short-term memory layer as ONNX. ONNX orders the gates
// i, o, f, c and the recurrent package's order is i, f, o, g.
func WriteLSTM(w io.Writer, l *recurrent.LSTM) error {
	if l == nil {
		return fmt.Errorf("export: LSTM needs an LSTM, got nil; pass the LSTM of a trained recurrent policy")
	}
	if err := checkRecurrent("LSTM", l.In, l.Hidden, l.Out,
		[][]float64{l.Xi, l.Xf, l.Xo, l.Xg}, [][]float64{l.Hi, l.Hf, l.Ho, l.Hg}, [][]float64{l.Bi, l.Bf, l.Bo, l.Bg}, l.Wy, l.By); err != nil {
		return err
	}
	H, I := l.Hidden, l.In
	W := concat(l.Xi, l.Xo, l.Xf, l.Xg)
	R := concat(l.Hi, l.Ho, l.Hf, l.Hg)
	B := make([]float64, 8*H)
	copy(B[0:H], l.Bi)
	copy(B[H:2*H], l.Bo)
	copy(B[2*H:3*H], l.Bf)
	copy(B[3*H:4*H], l.Bg)
	// The recurrent biases Rb are zero.
	return writeModel(w, recurrentModel{
		op: "LSTM", hidden: H, in: I, out: l.Out,
		stateInputs: []string{"h", "c"}, stateOutputs: []string{"h_out", "c_out"},
		W: W, R: R, B: B, Wo: l.Wy, Bo: l.By,
		opInputs:  []string{"x3", "W", "R", "B", "", "h", "c"},
		opOutputs: []string{"", "h_out", "c_out"},
	})
}

// SaveGRU writes the GRU as ONNX to the file at path.
func SaveGRU(path string, g *recurrent.GRU) error {
	return saveTo(path, func(w io.Writer) error { return WriteGRU(w, g) })
}

// SaveLSTM writes the LSTM as ONNX to the file at path.
func SaveLSTM(path string, l *recurrent.LSTM) error {
	return saveTo(path, func(w io.Writer) error { return WriteLSTM(w, l) })
}

func saveTo(path string, fn func(io.Writer) error) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); err == nil {
			err = cerr
		}
	}()
	return fn(f)
}

// checkRecurrent verifies the sizes of a layer before it is encoded, so a layer
// built by hand, without its constructor, gives an error and not a panic.
func checkRecurrent(op string, in, hidden, out int, w, r, b [][]float64, wo, bo []float64) error {
	if in < 1 || hidden < 1 || out < 1 {
		return fmt.Errorf("export: %s sizes must be positive; the layer is empty, train it before exporting", op)
	}
	for _, g := range w {
		if len(g) != hidden*in {
			return fmt.Errorf("export: %s input weights have %d values, want %d", op, len(g), hidden*in)
		}
	}
	for _, g := range r {
		if len(g) != hidden*hidden {
			return fmt.Errorf("export: %s recurrent weights have %d values, want %d", op, len(g), hidden*hidden)
		}
	}
	for _, g := range b {
		if len(g) != hidden {
			return fmt.Errorf("export: %s biases have %d values, want %d", op, len(g), hidden)
		}
	}
	if len(wo) != out*hidden || len(bo) != out {
		return fmt.Errorf("export: %s output head has sizes %d and %d, want %d and %d", op, len(wo), len(bo), out*hidden, out)
	}
	return nil
}

// recurrentModel is everything writeModel needs of one recurrent layer.
type recurrentModel struct {
	op                  string
	hidden, in, out     int
	stateInputs         []string
	stateOutputs        []string
	W, R, B, Wo, Bo     []float64
	opInputs, opOutputs []string
}

func concat(parts ...[]float64) []float64 {
	var out []float64
	for _, p := range parts {
		out = append(out, p...)
	}
	return out
}

// concatNegated concatenates the gate matrices in the order update, reset, candidate,
// with the update gate negated: ONNX's update gate is one minus the recurrent
// package's.
func concatNegated(update []float64, rest ...[]float64) []float64 {
	neg := make([]float64, len(update))
	for i, v := range update {
		neg[i] = -v
	}
	return concat(append([][]float64{neg}, rest...)...)
}

// writeModel encodes the ONNX model: a recurrent operator, the state in and out,
// and the output head as a Gemm on the new hidden state.
func writeModel(w io.Writer, m recurrentModel) error {
	if m.hidden < 1 || m.in < 1 || m.out < 1 {
		return fmt.Errorf("export: sizes must be positive; the layer is empty, train it before exporting")
	}
	gates := map[string]int{"GRU": 3, "LSTM": 4}[m.op]
	if len(m.W) != gates*m.hidden*m.in || len(m.R) != gates*m.hidden*m.hidden {
		return fmt.Errorf("export: %s weights have the wrong size", m.op)
	}
	batch := dimParam("batch")

	var g pbuf
	for _, n := range nodesOf(m) {
		g.message(1, n.encode())
	}
	g.string(2, "recurrent")
	g.message(5, tensorProto("W", []int64{1, int64(gates * m.hidden), int64(m.in)}, m.W).encode())
	g.message(5, tensorProto("R", []int64{1, int64(gates * m.hidden), int64(m.hidden)}, m.R).encode())
	g.message(5, tensorProto("B", []int64{1, int64(2 * gates * m.hidden)}, m.B).encode())
	g.message(5, tensorProto("Wo", []int64{int64(m.out), int64(m.hidden)}, m.Wo).encode())
	g.message(5, tensorProto("bo", []int64{int64(m.out)}, m.Bo).encode())
	g.message(5, int64Tensor("shape_x", []int64{1, -1, int64(m.in)}).encode())
	g.message(5, int64Tensor("shape_h", []int64{-1, int64(m.hidden)}).encode())

	g.message(11, valueInfo("obs", elemFloat, []dim{batch, dimValue(m.in)}).encode())
	g.message(11, valueInfo("h", elemFloat, stateDims(m, batch)).encode())
	if m.op == "LSTM" {
		g.message(11, valueInfo("c", elemFloat, stateDims(m, batch)).encode())
	}
	g.message(12, valueInfo("output", elemFloat, []dim{batch, dimValue(m.out)}).encode())
	g.message(12, valueInfo("h_out", elemFloat, stateDims(m, batch)).encode())
	if m.op == "LSTM" {
		g.message(12, valueInfo("c_out", elemFloat, stateDims(m, batch)).encode())
	}

	var model pbuf
	model.int(1, 8)                  // ir_version
	model.string(2, "gopher-reward") // producer_name
	model.message(7, g)              // graph
	var opset pbuf
	opset.int(2, 14)        // opset version
	model.message(8, opset) // opset_import

	_, err := w.Write(model)
	return err
}

func stateDims(m recurrentModel, batch dim) []dim {
	return []dim{dimValue(1), batch, dimValue(m.hidden)}
}

// nodesOf lists the graph's nodes: the input is reshaped to one time step, the
// recurrent operator runs, and the new hidden state goes through the output head.
func nodesOf(m recurrentModel) []nodeProto {
	recurrent := nodeProto{op: m.op, inputs: m.opInputs, outputs: m.opOutputs,
		attrs: []attrProto{intAttr("hidden_size", int64(m.hidden))}}
	if m.op == "GRU" {
		recurrent.attrs = append(recurrent.attrs, intAttr("linear_before_reset", 0))
	}
	return []nodeProto{
		{op: "Reshape", inputs: []string{"obs", "shape_x"}, outputs: []string{"x3"}},
		recurrent,
		{op: "Reshape", inputs: []string{"h_out", "shape_h"}, outputs: []string{"hflat"}},
		{op: "Gemm", inputs: []string{"hflat", "Wo", "bo"}, outputs: []string{"output"},
			attrs: []attrProto{intAttr("transB", 1)}},
	}
}

// ---- protobuf encoding ----

// pbuf is a protobuf message being encoded.
type pbuf []byte

func (b *pbuf) varint(v uint64) {
	for v >= 0x80 {
		*b = append(*b, byte(v)|0x80)
		v >>= 7
	}
	*b = append(*b, byte(v))
}

func (b *pbuf) key(field, wire int) { b.varint(uint64(field<<3 | wire)) }

func (b *pbuf) int(field int, v int64) {
	b.key(field, 0)
	b.varint(uint64(v))
}

func (b *pbuf) bytes(field int, v []byte) {
	b.key(field, 2)
	b.varint(uint64(len(v)))
	*b = append(*b, v...)
}

func (b *pbuf) string(field int, s string) { b.bytes(field, []byte(s)) }

func (b *pbuf) message(field int, m pbuf) { b.bytes(field, m) }

// packedFloats writes values as packed float32, the float_data of a tensor.
func (b *pbuf) packedFloats(field int, vs []float64) {
	var payload bytes.Buffer
	for _, v := range vs {
		_ = binary.Write(&payload, binary.LittleEndian, float32(v))
	}
	b.bytes(field, payload.Bytes())
}

// packedInts writes values as packed varints, such as the dims of a tensor.
func (b *pbuf) packedInts(field int, vs []int64) {
	var payload pbuf
	for _, v := range vs {
		payload.varint(uint64(v))
	}
	b.bytes(field, payload)
}

const (
	elemFloat = 1 // TensorProto.DataType FLOAT
	elemInt64 = 7 // TensorProto.DataType INT64
)

type tensorProtoOut struct {
	name  string
	dims  []int64
	dtype int
	f     []float64
	i     []int64
}

func tensorProto(name string, dims []int64, values []float64) tensorProtoOut {
	return tensorProtoOut{name: name, dims: dims, dtype: elemFloat, f: values}
}

func int64Tensor(name string, values []int64) tensorProtoOut {
	return tensorProtoOut{name: name, dims: []int64{int64(len(values))}, dtype: elemInt64, i: values}
}

func (t tensorProtoOut) encode() pbuf {
	var b pbuf
	b.packedInts(1, t.dims)
	b.int(2, int64(t.dtype))
	b.string(8, t.name)
	if t.dtype == elemFloat {
		b.packedFloats(4, t.f)
	} else {
		var payload pbuf
		for _, v := range t.i {
			payload.varint(uint64(v))
		}
		b.bytes(7, payload)
	}
	return b
}

type attrProto struct {
	name string
	i    int64
}

func intAttr(name string, v int64) attrProto { return attrProto{name: name, i: v} }

func (a attrProto) encode() pbuf {
	var b pbuf
	b.string(1, a.name)
	b.int(3, a.i)
	b.int(20, 2) // type INT
	return b
}

type nodeProto struct {
	op      string
	inputs  []string
	outputs []string
	attrs   []attrProto
}

func (n nodeProto) encode() pbuf {
	var b pbuf
	for _, s := range n.inputs {
		b.string(1, s)
	}
	for _, s := range n.outputs {
		b.string(2, s)
	}
	b.string(4, n.op)
	for _, a := range n.attrs {
		b.message(5, a.encode())
	}
	return b
}

// dim is one dimension of a tensor: a fixed value or a named symbol.
type dim struct {
	value int64
	param string
}

func dimValue(v int) dim       { return dim{value: int64(v)} }
func dimParam(name string) dim { return dim{param: name} }

type valueInfoOut struct {
	name  string
	elem  int
	shape []dim
}

func valueInfo(name string, elem int, shape []dim) valueInfoOut {
	return valueInfoOut{name: name, elem: elem, shape: shape}
}

func (v valueInfoOut) encode() pbuf {
	var shape pbuf
	for _, d := range v.shape {
		var dd pbuf
		if d.param != "" {
			dd.string(2, d.param)
		} else {
			dd.int(1, d.value)
		}
		shape.message(1, dd)
	}
	var tensorType pbuf
	tensorType.int(1, int64(v.elem))
	tensorType.message(2, shape)
	var typ pbuf
	typ.message(1, tensorType)
	var b pbuf
	b.string(1, v.name)
	b.message(2, typ)
	return b
}
