package export

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"

	"github.com/breskos/gopher-learn/nn"
)

// MaxModelBytes limits how much ReadNetwork reads, so a corrupt or hostile file
// cannot exhaust memory.
const MaxModelBytes = 256 << 20

// ReadNetwork reads a feed-forward network written by Network: the dense layers
// (Gemm, with optional LayerNormalization or BatchNormalization and an
// activation), the output and the optional labels. It is the inverse of Network
// up to float32 precision, which the ONNX format stores the weights in, for
// predictions. A batch normalization is read with its gain, shift, running
// statistics and epsilon; its training settings (momentum, renormalization
// limits and the count of its updates) are not in ONNX and take the defaults,
// so continue training from the persist format, not from ONNX.
func ReadNetwork(r io.Reader) (*nn.Network, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxModelBytes+1))
	if err != nil {
		return nil, err
	}
	if len(b) > MaxModelBytes {
		return nil, fmt.Errorf("export: model is larger than %d bytes (export.MaxModelBytes); the file is not a network written by export.WriteNetwork, or it is corrupt", MaxModelBytes)
	}
	return decodeNetwork(b)
}

// LoadNetwork reads the network in the ONNX file at path.
func LoadNetwork(path string) (*nn.Network, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }() // read-only file
	return ReadNetwork(f)
}

// ---- protobuf wire format ----

// field is one field of a protobuf message: a varint value, a fixed-width value,
// or a length-delimited payload.
type field struct {
	num  int
	wire int
	v    uint64
	b    []byte
}

var errTruncated = errors.New("export: truncated protobuf message; the file was cut short, write it again with export.WriteNetwork")

// fields splits a message into its fields, in order.
func fields(b []byte) ([]field, error) {
	var out []field
	for len(b) > 0 {
		key, n := binary.Uvarint(b)
		if n <= 0 {
			return nil, errTruncated
		}
		b = b[n:]
		f := field{num: int(key >> 3), wire: int(key & 7)}
		switch f.wire {
		case 0: // varint
			v, n := binary.Uvarint(b)
			if n <= 0 {
				return nil, errTruncated
			}
			f.v, b = v, b[n:]
		case 1: // fixed64
			if len(b) < 8 {
				return nil, errTruncated
			}
			f.v, b = binary.LittleEndian.Uint64(b), b[8:]
		case 2: // length-delimited
			l, n := binary.Uvarint(b)
			if n <= 0 || l > uint64(len(b)-n) {
				return nil, errTruncated
			}
			b = b[n:]
			f.b, b = b[:l], b[l:]
		case 5: // fixed32
			if len(b) < 4 {
				return nil, errTruncated
			}
			f.v, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			return nil, fmt.Errorf("export: unsupported protobuf wire type %d; the file is not an ONNX model or it is corrupt", f.wire)
		}
		out = append(out, f)
	}
	return out, nil
}

// packedVarints decodes a packed or unpacked repeated varint field.
func packedVarints(f field) ([]int64, error) {
	if f.wire == 0 {
		return []int64{int64(f.v)}, nil
	}
	var out []int64
	for b := f.b; len(b) > 0; {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			return nil, errTruncated
		}
		out = append(out, int64(v))
		b = b[n:]
	}
	return out, nil
}

// packedFloats decodes a packed or unpacked repeated float field.
func packedFloats(f field) ([]float64, error) {
	if f.wire == 5 {
		return []float64{float64(math.Float32frombits(uint32(f.v)))}, nil
	}
	if len(f.b)%4 != 0 {
		return nil, errTruncated
	}
	out := make([]float64, len(f.b)/4)
	for i := range out {
		out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(f.b[4*i:])))
	}
	return out, nil
}

// ---- the ONNX messages used by Network ----

type tensor struct {
	name   string
	dims   []int64
	floats []float64
	ints   []int64
}

type attribute struct {
	name string
	i    int64
	f    float64
	ints []int64
	s    string
}

type node struct {
	op      string
	inputs  []string
	outputs []string
	attrs   map[string]attribute
}

func decodeTensor(b []byte) (tensor, error) {
	fs, err := fields(b)
	if err != nil {
		return tensor{}, err
	}
	var t tensor
	for _, f := range fs {
		switch f.num {
		case 1: // dims
			d, err := packedVarints(f)
			if err != nil {
				return tensor{}, err
			}
			t.dims = append(t.dims, d...)
		case 4: // float_data
			v, err := packedFloats(f)
			if err != nil {
				return tensor{}, err
			}
			t.floats = append(t.floats, v...)
		case 7: // int64_data
			v, err := packedVarints(f)
			if err != nil {
				return tensor{}, err
			}
			t.ints = append(t.ints, v...)
		case 8:
			t.name = string(f.b)
		}
	}
	return t, nil
}

func decodeAttribute(b []byte) (attribute, error) {
	fs, err := fields(b)
	if err != nil {
		return attribute{}, err
	}
	var a attribute
	for _, f := range fs {
		switch f.num {
		case 1:
			a.name = string(f.b)
		case 2:
			a.f = float64(math.Float32frombits(uint32(f.v)))
		case 3:
			a.i = int64(f.v)
		case 4:
			a.s = string(f.b)
		case 8:
			v, err := packedVarints(f)
			if err != nil {
				return attribute{}, err
			}
			a.ints = append(a.ints, v...)
		}
	}
	return a, nil
}

func decodeNode(b []byte) (node, error) {
	fs, err := fields(b)
	if err != nil {
		return node{}, err
	}
	n := node{attrs: map[string]attribute{}}
	for _, f := range fs {
		switch f.num {
		case 1:
			n.inputs = append(n.inputs, string(f.b))
		case 2:
			n.outputs = append(n.outputs, string(f.b))
		case 4:
			n.op = string(f.b)
		case 5:
			a, err := decodeAttribute(f.b)
			if err != nil {
				return node{}, err
			}
			n.attrs[a.name] = a
		}
	}
	return n, nil
}

// decodeNetwork rebuilds the network from the bytes of a model.
func decodeNetwork(b []byte) (*nn.Network, error) {
	model, err := fields(b)
	if err != nil {
		return nil, err
	}
	meta := map[string]string{}
	var graph []field
	for _, f := range model {
		switch f.num {
		case 7:
			graph, err = fields(f.b)
			if err != nil {
				return nil, err
			}
		case 14: // metadata_props
			kv, err := fields(f.b)
			if err != nil {
				return nil, err
			}
			var k, v string
			for _, x := range kv {
				switch x.num {
				case 1:
					k = string(x.b)
				case 2:
					v = string(x.b)
				}
			}
			meta[k] = v
		}
	}
	if graph == nil {
		return nil, errors.New("export: model has no graph; read a model written by export.WriteNetwork")
	}
	if kind := meta["gopher-learn"]; kind != "network" {
		return nil, fmt.Errorf("export: model holds %q, want a network; read recurrent models with export.ReadGRU or export.ReadLSTM", kind)
	}

	var nodes []node
	inits := map[string]tensor{}
	for _, f := range graph {
		switch f.num {
		case 1:
			n, err := decodeNode(f.b)
			if err != nil {
				return nil, err
			}
			nodes = append(nodes, n)
		case 5:
			t, err := decodeTensor(f.b)
			if err != nil {
				return nil, err
			}
			inits[t.name] = t
		}
	}
	net, err := buildNetwork(nodes, inits)
	if err != nil {
		return nil, err
	}
	if raw, ok := meta["labels"]; ok {
		if err := json.Unmarshal([]byte(raw), &net.Labels); err != nil {
			return nil, fmt.Errorf("export: labels: %w", err)
		}
	}
	if err := net.Validate(); err != nil {
		return nil, fmt.Errorf("export: %w", err)
	}
	return net, nil
}

var activations = map[string]nn.Activation{
	"Sigmoid": nn.Sigmoid,
	"Tanh":    nn.Tanh,
	"Relu":    nn.ReLU,
	"Softmax": nn.Softmax,
}

// buildNetwork walks the nodes in the order Network writes them: each layer is an
// optional BatchNormalization of its inputs, a Gemm, an optional
// LayerNormalization or BatchNormalization and an optional activation; the graph ends
// with an Identity to "output" and an optional ArgMax to "label".
func buildNetwork(nodes []node, inits map[string]tensor) (*nn.Network, error) {
	cur := "input"
	net := &nn.Network{}
	i := 0
	next := func(input string) (node, bool) {
		if i < len(nodes) && len(nodes[i].inputs) > 0 && nodes[i].inputs[0] == input {
			return nodes[i], true
		}
		return node{}, false
	}
	var pending *nn.LayerBatchNorm // a batch normalization of the next layer's inputs
	for i < len(nodes) {
		n, _ := next(cur)
		switch n.op {
		case "BatchNormalization":
			if pending != nil {
				return nil, errors.New("export: two BatchNormalization nodes before a Gemm; the file was not written by export.WriteNetwork")
			}
			i++
			bn, err := readBatchNorm(n, inits, true)
			if err != nil {
				return nil, err
			}
			pending, cur = bn, n.outputs[0]
		case "Gemm":
			i++
			if len(n.inputs) != 3 || len(n.outputs) != 1 {
				return nil, errors.New("export: Gemm needs an input, weights, biases and one output; the reader reads the layout export.WriteNetwork writes")
			}
			if tb, ok := n.attrs["transB"]; !ok || tb.i != 1 {
				return nil, errors.New("export: Gemm must have transB=1, the layout export.WriteNetwork writes; export the network again with export.WriteNetwork")
			}
			w, okW := inits[n.inputs[1]]
			bias, okB := inits[n.inputs[2]]
			if !okW || !okB || len(w.dims) != 2 || len(bias.dims) != 1 {
				return nil, errors.New("export: Gemm weights or biases are missing or malformed; the file is corrupt or was not written by export.WriteNetwork")
			}
			layer := &nn.Layer{Outputs: int(w.dims[0]), Inputs: int(w.dims[1]), Weights: w.floats, Biases: bias.floats, Activation: nn.Linear, Batch: pending}
			pending = nil
			cur = n.outputs[0]
			if ln, ok := next(cur); ok && ln.op == "LayerNormalization" {
				i++
				if len(ln.inputs) != 3 || len(ln.outputs) != 1 {
					return nil, errors.New("export: LayerNormalization needs an input, a gain, a shift and one output; the file was not written by export.WriteNetwork")
				}
				gain, okG := inits[ln.inputs[1]]
				shift, okS := inits[ln.inputs[2]]
				if !okG || !okS {
					return nil, errors.New("export: LayerNormalization parameters are missing; the file is corrupt or was not written by export.WriteNetwork")
				}
				layer.Norm, layer.Gain, layer.Shift = true, gain.floats, shift.floats
				cur = ln.outputs[0]
			}
			if bn, ok := next(cur); ok && bn.op == "BatchNormalization" && layer.Batch == nil {
				i++
				b, err := readBatchNorm(bn, inits, false)
				if err != nil {
					return nil, err
				}
				layer.Batch, cur = b, bn.outputs[0]
			}
			if act, ok := next(cur); ok {
				if a, known := activations[act.op]; known {
					if len(act.outputs) != 1 {
						return nil, fmt.Errorf("export: %s needs one output; the file was not written by export.WriteNetwork", act.op)
					}
					i++
					layer.Activation = a
					cur = act.outputs[0]
				}
			}
			net.Layers = append(net.Layers, layer)
		case "Identity":
			i++
			if len(n.outputs) != 1 || n.outputs[0] != "output" {
				return nil, errors.New("export: the output must be named output, as export.WriteNetwork names it; rename the graph output or export the network again")
			}
			cur = "output"
		case "ArgMax":
			// The label is derived from the outputs and the labels; the node is
			// checked and then ignored.
			if len(n.outputs) != 1 {
				return nil, errors.New("export: ArgMax needs one output; the file was not written by export.WriteNetwork")
			}
			i++
		default:
			return nil, fmt.Errorf("export: unsupported operator %q; the reader knows Gemm, LayerNormalization, BatchNormalization, Sigmoid, Tanh, Relu, Softmax, Identity and ArgMax, the operators export.WriteNetwork writes", n.op)
		}
	}
	if pending != nil {
		return nil, errors.New("export: a BatchNormalization is not followed by a Gemm; the file was not written by export.WriteNetwork")
	}
	if len(net.Layers) == 0 {
		return nil, errors.New("export: the model has no layers; export a network with at least one layer")
	}
	if cur != "output" {
		return nil, errors.New("export: the graph does not end at the output; the file was not written by export.WriteNetwork")
	}
	return net, nil
}

// readBatchNorm reads a BatchNormalization node in inference mode: the input,
// the gain, the shift, the running mean and variance, and epsilon.
func readBatchNorm(n node, inits map[string]tensor, inputs bool) (*nn.LayerBatchNorm, error) {
	if len(n.inputs) != 5 || len(n.outputs) != 1 {
		return nil, errors.New("export: BatchNormalization needs an input, a gain, a shift, a mean, a variance and one output; the file was not written by export.WriteNetwork")
	}
	var vals [4][]float64
	for k, name := range n.inputs[1:] {
		t, ok := inits[name]
		if !ok {
			return nil, errors.New("export: BatchNormalization parameters are missing; the file is corrupt or was not written by export.WriteNetwork")
		}
		vals[k] = t.floats
	}
	cfg := nn.BatchNorm{Inputs: inputs, Momentum: nn.DefaultBatchNormMomentum, Eps: nn.DefaultBatchNormEps}
	if e, ok := n.attrs["epsilon"]; ok {
		cfg.Eps = e.f
	}
	return &nn.LayerBatchNorm{BatchNorm: cfg, Gain: vals[0], Shift: vals[1], Mean: vals[2], Var: vals[3]}, nil
}
