package export

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

var errRead = errors.New("injected read fault")

type brokenReader struct{}

func (brokenReader) Read([]byte) (int, error) { return 0, errRead }

func TestReadNetworkReportsReadFaults(t *testing.T) {
	if _, err := ReadNetwork(brokenReader{}); !errors.Is(err, errRead) {
		t.Errorf("read fault: %v", err)
	}
}

func TestPackedFieldsAcceptUnpackedValues(t *testing.T) {
	v, err := packedVarints(field{wire: 0, v: 7})
	if err != nil || len(v) != 1 || v[0] != 7 {
		t.Fatalf("unpacked varint: %v %v", v, err)
	}
	if _, err := packedVarints(field{wire: 2, b: []byte{0x80}}); err == nil {
		t.Error("truncated packed varints accepted")
	}
	f, err := packedFloats(field{wire: 5, v: uint64(math.Float32bits(1.5))})
	if err != nil || len(f) != 1 || f[0] != 1.5 {
		t.Fatalf("unpacked float: %v %v", f, err)
	}
	if _, err := packedFloats(field{wire: 2, b: []byte{1, 2, 3}}); err == nil {
		t.Error("packed floats of three bytes accepted")
	}
}

func TestDecodeTensorAndAttributeReadEachField(t *testing.T) {
	var b pbuf
	b.int(1, 3)                 // dims, unpacked
	b.bytes(4, []byte{1, 2, 3}) // float_data of three bytes: malformed
	if _, err := decodeTensor(b); err == nil {
		t.Error("tensor with malformed float data accepted")
	}
	var c pbuf
	c.bytes(7, []byte{0x80}) // int64_data, truncated varint
	if _, err := decodeTensor(c); err == nil {
		t.Error("tensor with truncated int64 data accepted")
	}
	var d pbuf
	d.string(8, "w")
	d.int(7, 2)
	tn, err := decodeTensor(d)
	if err != nil || tn.name != "w" {
		t.Fatalf("named tensor: %+v %v", tn, err)
	}

	var a pbuf
	a.string(4, "mode")
	at, err := decodeAttribute(a)
	if err != nil || at.s != "mode" {
		t.Fatalf("string attribute: %+v %v", at, err)
	}
	var e pbuf
	e.bytes(8, []byte{0x80})
	if _, err := decodeAttribute(e); err == nil {
		t.Error("attribute with truncated ints accepted")
	}
}

func TestBuildNetworkRejectsMalformedGraphs(t *testing.T) {
	argmax := node{op: "ArgMax", inputs: []string{"input"}, outputs: []string{"a", "b"}}
	if _, err := buildNetwork([]node{argmax}, nil); err == nil {
		t.Error("ArgMax with two outputs accepted")
	}
	if _, err := buildNetwork(nil, nil); err == nil {
		t.Error("graph without layers accepted")
	}
	inits := map[string]tensor{
		"W": {name: "W", dims: []int64{1, 1}, floats: []float64{1}},
		"b": {name: "b", dims: []int64{1}, floats: []float64{0}},
	}
	gemm := node{
		op: "Gemm", inputs: []string{"input", "W", "b"}, outputs: []string{"hidden"},
		attrs: map[string]attribute{"transB": {i: 1}},
	}
	if _, err := buildNetwork([]node{gemm}, inits); err == nil || !strings.Contains(err.Error(), "output") {
		t.Errorf("graph that does not end at the output: %v", err)
	}
}

func TestReadNetworkRejectsBadLabels(t *testing.T) {
	net, err := nn.New(nn.Config{Inputs: 2, Hidden: []int{3}, Outputs: 2, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	net.Labels = []string{"ab", "cd"}
	var buf bytes.Buffer
	if err := WriteNetwork(&buf, net); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	broken := bytes.Replace(raw, []byte(`"cd"]`), []byte(`"cd"}`), 1)
	if bytes.Equal(raw, broken) {
		t.Fatal("no labels found in the exported model")
	}
	if _, err := ReadNetwork(bytes.NewReader(broken)); err == nil || !strings.Contains(err.Error(), "labels") {
		t.Errorf("malformed labels: %v", err)
	}
}

func TestReadRecurrentRejectsAnotherOperator(t *testing.T) {
	var buf bytes.Buffer
	if err := writeModel(&buf, recurrentModel{op: "GRU", hidden: 1, in: 1, out: 1,
		W: make([]float64, 3), R: make([]float64, 3), B: make([]float64, 6), Wo: []float64{1}, Bo: []float64{0}}); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadLSTM(bytes.NewReader(buf.Bytes())); err == nil {
		t.Error("GRU file read as an LSTM")
	}
	if _, err := ReadGRU(bytes.NewReader([]byte("garbage"))); err == nil {
		t.Error("garbage read as a GRU")
	}
	if _, err := ReadLSTM(bytes.NewReader([]byte("garbage"))); err == nil {
		t.Error("garbage read as an LSTM")
	}
}

func TestRecurrentFileChecksItsSizes(t *testing.T) {
	if err := (recurrentFile{}).checkSizes(3, 1, 1, 1); err == nil {
		t.Error("empty weights accepted")
	}
}

func TestWriteModelChecksItsSizes(t *testing.T) {
	var buf bytes.Buffer
	if err := writeModel(&buf, recurrentModel{op: "GRU"}); err == nil {
		t.Error("zero sizes accepted")
	}
	if err := writeModel(&buf, recurrentModel{op: "GRU", hidden: 1, in: 1, out: 1, W: []float64{1}}); err == nil {
		t.Error("weights of the wrong size accepted")
	}
}
