package export

import (
	"errors"
	"fmt"
	"io"
	"os"

	"github.com/breskos/gopher-reward/recurrent"
)

// ReadGRU reads a GRU written by GRU. It inverts the gate conversion, so the
// result has the weights of the original network up to float32 precision.
func ReadGRU(r io.Reader) (*recurrent.GRU, error) {
	m, err := readRecurrent(r, "GRU")
	if err != nil {
		return nil, err
	}
	H, I, O := m.hidden, m.in, m.out
	if err := m.checkSizes(3, H, I, O); err != nil {
		return nil, err
	}
	if err := requireZero(m.B[3*H:], "GRU recurrent biases"); err != nil {
		return nil, err
	}
	W, R, B := m.W, m.R, m.B
	// The update gate was negated on writing; negate it back.
	return &recurrent.GRU{
		In: I, Hidden: H, Out: O,
		Wz: negate(W[:H*I]), Wr: copyOf(W[H*I : 2*H*I]), Wh: copyOf(W[2*H*I:]),
		Uz: negate(R[:H*H]), Ur: copyOf(R[H*H : 2*H*H]), Uh: copyOf(R[2*H*H:]),
		Bz: negate(B[:H]), Br: copyOf(B[H : 2*H]), Bh: copyOf(B[2*H : 3*H]),
		Wo: copyOf(m.Wo), Bo: copyOf(m.Bo),
	}, nil
}

// ReadLSTM reads an LSTM written by LSTM. It inverts the gate reordering, so the
// result has the weights of the original layer up to float32 precision.
func ReadLSTM(r io.Reader) (*recurrent.LSTM, error) {
	m, err := readRecurrent(r, "LSTM")
	if err != nil {
		return nil, err
	}
	H, I, O := m.hidden, m.in, m.out
	if err := m.checkSizes(4, H, I, O); err != nil {
		return nil, err
	}
	if err := requireZero(m.B[4*H:], "LSTM recurrent biases"); err != nil {
		return nil, err
	}
	W, R, B := m.W, m.R, m.B
	// ONNX order is i, o, f, c; the layer's is i, f, o, g.
	return &recurrent.LSTM{
		In: I, Hidden: H, Out: O,
		Xi: copyOf(W[:H*I]), Xo: copyOf(W[H*I : 2*H*I]), Xf: copyOf(W[2*H*I : 3*H*I]), Xg: copyOf(W[3*H*I:]),
		Hi: copyOf(R[:H*H]), Ho: copyOf(R[H*H : 2*H*H]), Hf: copyOf(R[2*H*H : 3*H*H]), Hg: copyOf(R[3*H*H:]),
		Bi: copyOf(B[:H]), Bo: copyOf(B[H : 2*H]), Bf: copyOf(B[2*H : 3*H]), Bg: copyOf(B[3*H : 4*H]),
		Wy: copyOf(m.Wo), By: copyOf(m.Bo),
	}, nil
}

// LoadGRU reads the GRU in the ONNX file at path.
func LoadGRU(path string) (*recurrent.GRU, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	return ReadGRU(f)
}

// LoadLSTM reads the LSTM in the ONNX file at path.
func LoadLSTM(path string) (*recurrent.LSTM, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	return ReadLSTM(f)
}

// recurrentFile is the content of a recurrent model that the readers need.
type recurrentFile struct {
	hidden, in, out int
	W, R, B         []float64 // ONNX operator weights, one direction
	Wo, Bo          []float64 // output head
}

// checkSizes verifies the tensor sizes for a layer with gates gates.
func (m recurrentFile) checkSizes(gates, H, I, O int) error {
	if len(m.W) != gates*H*I || len(m.R) != gates*H*H || len(m.B) != 2*gates*H {
		return fmt.Errorf("export: recurrent weights have sizes %d, %d, %d; want %d, %d, %d",
			len(m.W), len(m.R), len(m.B), gates*H*I, gates*H*H, 2*gates*H)
	}
	if len(m.Wo) != O*H || len(m.Bo) != O {
		return fmt.Errorf("export: output head has sizes %d and %d, want %d and %d", len(m.Wo), len(m.Bo), O*H, O)
	}
	return nil
}

// readRecurrent decodes a model with one recurrent operator of the given type and
// the output head.
func readRecurrent(r io.Reader, op string) (recurrentFile, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxModelBytes+1))
	if err != nil {
		return recurrentFile{}, err
	}
	if len(b) > MaxModelBytes {
		return recurrentFile{}, fmt.Errorf("export: model is larger than %d bytes (export.MaxModelBytes); the file is not a recurrent model written by this package, or it is corrupt", MaxModelBytes)
	}
	nodes, inits, err := decodeGraph(b)
	if err != nil {
		return recurrentFile{}, err
	}
	var rec *node
	var head *node
	for i := range nodes {
		switch nodes[i].op {
		case op:
			rec = &nodes[i]
		case "Gemm":
			head = &nodes[i]
		}
	}
	if rec == nil {
		return recurrentFile{}, fmt.Errorf("export: the model has no %s operator; read a GRU with export.ReadGRU and an LSTM with export.ReadLSTM", op)
	}
	if head == nil || len(head.inputs) != 3 {
		return recurrentFile{}, errors.New("export: the model has no output head; the file was not written by export.WriteGRU or export.WriteLSTM")
	}
	if a, ok := rec.attrs["linear_before_reset"]; ok && a.i != 0 {
		return recurrentFile{}, errors.New("export: GRU with linear_before_reset is not supported; the reader reads GRUs written by export.WriteGRU, which leaves it at 0")
	}
	hid, ok := rec.attrs["hidden_size"]
	if !ok || hid.i < 1 {
		return recurrentFile{}, errors.New("export: the recurrent operator has no hidden_size; the file was not written by export.WriteGRU or export.WriteLSTM")
	}
	get := func(name string) ([]float64, error) {
		t, ok := inits[name]
		if !ok {
			return nil, fmt.Errorf("export: initializer %q is missing; the file is corrupt or was not written by export.WriteGRU or export.WriteLSTM", name)
		}
		return t.floats, nil
	}
	var out recurrentFile
	out.hidden = int(hid.i)
	if out.W, err = get(rec.inputs[1]); err != nil {
		return out, err
	}
	if out.R, err = get(rec.inputs[2]); err != nil {
		return out, err
	}
	if out.B, err = get(rec.inputs[3]); err != nil {
		return out, err
	}
	if out.Wo, err = get(head.inputs[1]); err != nil {
		return out, err
	}
	if out.Bo, err = get(head.inputs[2]); err != nil {
		return out, err
	}
	wt, ok := inits[head.inputs[1]]
	if !ok || len(wt.dims) != 2 {
		return out, errors.New("export: the output weights must be a matrix; the file was not written by export.WriteGRU or export.WriteLSTM")
	}
	out.out = int(wt.dims[0])
	if out.hidden < 1 || len(out.W) == 0 || len(out.W)%(gatesOf(op)*out.hidden) != 0 {
		return out, errors.New("export: the recurrent weights do not match the hidden size; the file is corrupt")
	}
	out.in = len(out.W) / (gatesOf(op) * out.hidden)
	return out, nil
}

func gatesOf(op string) int {
	if op == "LSTM" {
		return 4
	}
	return 3
}

// decodeGraph returns the nodes and the initializers of the model's graph.
func decodeGraph(b []byte) ([]node, map[string]tensor, error) {
	model, err := fields(b)
	if err != nil {
		return nil, nil, err
	}
	var graph []field
	for _, f := range model {
		if f.num == 7 {
			if graph, err = fields(f.b); err != nil {
				return nil, nil, err
			}
		}
	}
	var nodes []node
	inits := map[string]tensor{}
	for _, f := range graph {
		switch f.num {
		case 1:
			n, err := decodeNode(f.b)
			if err != nil {
				return nil, nil, err
			}
			nodes = append(nodes, n)
		case 5:
			t, err := decodeTensor(f.b)
			if err != nil {
				return nil, nil, err
			}
			inits[t.name] = t
		}
	}
	return nodes, inits, nil
}

func requireZero(v []float64, what string) error {
	for _, x := range v {
		if x != 0 {
			return fmt.Errorf("export: %s are not zero, which the layer does not have; the model uses a feature this reader does not support", what)
		}
	}
	return nil
}

func negate(v []float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = -x
	}
	return out
}

func copyOf(v []float64) []float64 {
	return append([]float64(nil), v...)
}
