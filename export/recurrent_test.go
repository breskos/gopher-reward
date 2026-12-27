package export

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-reward/recurrent"
)

// ortCase is one step of a recurrent network as ONNX Runtime computed it, with the
// Go step's result for the same weights. The fixtures in testdata/recurrent were
// made with onnxruntime 1.19 from the same networks.
type ortCase struct {
	Model     string    `json:"model"`
	Obs       []float64 `json:"obs"`
	State     []float64 `json:"state"`
	Output    []float64 `json:"output"`
	NextState []float64 `json:"next_state"`
	GoOutput  []float64 `json:"go_output"`
	GoNext    []float64 `json:"go_next"`
}

const float32Tol = 1e-5

func loadOrtCases(t *testing.T) []ortCase {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "recurrent", "ort_cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cs []ortCase
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	return cs
}

func near(t *testing.T, what string, got, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range got {
		if math.Abs(got[i]-want[i]) > float32Tol {
			t.Fatalf("%s[%d] = %v, want %v", what, i, got[i], want[i])
		}
	}
}

// TestReadGRUMatchesOnnxRuntime checks that the GRU read from the file gives the
// outputs ONNX Runtime gives for the same model and inputs.
func TestReadGRUMatchesOnnxRuntime(t *testing.T) {
	g, err := LoadGRU(filepath.Join("testdata", "recurrent", "gru.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, c := range loadOrtCases(t) {
		if c.Model != "gru" {
			continue
		}
		n++
		out, next, err := g.Step(c.State, c.Obs)
		if err != nil {
			t.Fatal(err)
		}
		near(t, "output", out, c.Output)
		near(t, "state", next, c.NextState)
		near(t, "Go output", out, c.GoOutput)
	}
	if n == 0 {
		t.Fatal("no GRU cases in the fixtures")
	}
}

// TestReadLSTMMatchesOnnxRuntime does the same for the LSTM, whose state is h
// followed by c.
func TestReadLSTMMatchesOnnxRuntime(t *testing.T) {
	l, err := LoadLSTM(filepath.Join("testdata", "recurrent", "lstm.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, c := range loadOrtCases(t) {
		if c.Model != "lstm" {
			continue
		}
		n++
		out, next, err := l.Step(c.State, c.Obs)
		if err != nil {
			t.Fatal(err)
		}
		near(t, "output", out, c.Output)
		near(t, "state", next, c.NextState)
		near(t, "Go output", out, c.GoOutput)
	}
	if n == 0 {
		t.Fatal("no LSTM cases in the fixtures")
	}
}

// TestGRURoundTrip writes a random GRU and reads it back: the weights and the
// steps are the same up to float32 precision.
func TestGRURoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	g, err := recurrent.NewGRU(3, 5, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteGRU(&buf, g); err != nil {
		t.Fatal(err)
	}
	back, err := ReadGRU(&buf)
	if err != nil {
		t.Fatal(err)
	}
	state := g.NewState()
	backState := back.NewState()
	for range 6 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		want, nextWant, err := g.Step(state, x)
		if err != nil {
			t.Fatal(err)
		}
		got, nextGot, err := back.Step(backState, x)
		if err != nil {
			t.Fatal(err)
		}
		near(t, "output", got, want)
		near(t, "state", nextGot, nextWant)
		state, backState = nextWant, nextGot
	}
}

// TestLSTMRoundTrip does the same for the LSTM.
func TestLSTMRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	l, err := recurrent.NewLSTM(3, 5, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteLSTM(&buf, l); err != nil {
		t.Fatal(err)
	}
	back, err := ReadLSTM(&buf)
	if err != nil {
		t.Fatal(err)
	}
	state := l.NewState()
	backState := back.NewState()
	for range 6 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		want, nextWant, err := l.Step(state, x)
		if err != nil {
			t.Fatal(err)
		}
		got, nextGot, err := back.Step(backState, x)
		if err != nil {
			t.Fatal(err)
		}
		near(t, "output", got, want)
		near(t, "state", nextGot, nextWant)
		state, backState = nextWant, nextGot
	}
}

// TestSaveAndLoadRecurrent writes both kinds to files and loads them again.
func TestSaveAndLoadRecurrent(t *testing.T) {
	dir := t.TempDir()
	rng := rand.New(rand.NewPCG(5, 6))
	g, _ := recurrent.NewGRU(2, 3, 2, rng)
	l, _ := recurrent.NewLSTM(2, 3, 2, rng)
	if err := SaveGRU(filepath.Join(dir, "g.onnx"), g); err != nil {
		t.Fatal(err)
	}
	if err := SaveLSTM(filepath.Join(dir, "l.onnx"), l); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadGRU(filepath.Join(dir, "g.onnx")); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadLSTM(filepath.Join(dir, "l.onnx")); err != nil {
		t.Fatal(err)
	}
}

// TestRecurrentExportRejectsBadInput covers the writers' and readers' error paths.
func TestRecurrentExportRejectsBadInput(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	g, _ := recurrent.NewGRU(2, 3, 2, rng)
	l, _ := recurrent.NewLSTM(2, 3, 2, rng)
	var buf bytes.Buffer

	if err := WriteGRU(&buf, nil); err == nil {
		t.Error("a nil GRU was written")
	}
	if err := WriteLSTM(&buf, nil); err == nil {
		t.Error("a nil LSTM was written")
	}
	if err := WriteGRU(&buf, &recurrent.GRU{In: 0, Hidden: 3, Out: 1}); err == nil {
		t.Error("a GRU with no inputs was written")
	}
	if err := WriteGRU(&buf, &recurrent.GRU{In: 2, Hidden: 3, Out: 1}); err == nil {
		t.Error("a GRU with empty weights was written")
	}
	if err := WriteLSTM(&buf, &recurrent.LSTM{In: 2, Hidden: 3, Out: 1}); err == nil {
		t.Error("an LSTM with empty weights was written")
	}
	if err := SaveGRU(filepath.Join(t.TempDir(), "missing", "g.onnx"), g); err == nil {
		t.Error("a GRU was saved to a missing folder")
	}
	if err := SaveLSTM(filepath.Join(t.TempDir(), "missing", "l.onnx"), l); err == nil {
		t.Error("an LSTM was saved to a missing folder")
	}

	var gruFile, lstmFile bytes.Buffer
	if err := WriteGRU(&gruFile, g); err != nil {
		t.Fatal(err)
	}
	if err := WriteLSTM(&lstmFile, l); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadGRU(bytes.NewReader(lstmFile.Bytes())); err == nil {
		t.Error("an LSTM file was read as a GRU")
	}
	if _, err := ReadLSTM(bytes.NewReader(gruFile.Bytes())); err == nil {
		t.Error("a GRU file was read as an LSTM")
	}
	if _, err := ReadGRU(bytes.NewReader([]byte{0xff, 0xff})); err == nil {
		t.Error("garbage was read as a GRU")
	}
	if _, err := LoadGRU(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Error("a missing file was loaded")
	}
	if _, err := LoadLSTM(filepath.Join(t.TempDir(), "absent.onnx")); err == nil {
		t.Error("a missing file was loaded as an LSTM")
	}
}

// TestRecurrentSizeChecks covers the size checks of the writer and of the reader.
func TestRecurrentSizeChecks(t *testing.T) {
	ok := []float64{1, 2, 3, 4, 5, 6}
	if err := checkRecurrent("GRU", 2, 3, 1, [][]float64{ok, ok, ok}, [][]float64{make([]float64, 9), make([]float64, 9), make([]float64, 9)},
		[][]float64{make([]float64, 3), make([]float64, 3), make([]float64, 3)}, make([]float64, 3), make([]float64, 1)); err != nil {
		t.Fatalf("correct sizes rejected: %v", err)
	}
	short := []float64{1}
	cases := map[string]func() error{
		"input weights": func() error {
			return checkRecurrent("GRU", 2, 3, 1, [][]float64{short, ok, ok}, nil, nil, nil, nil)
		},
		"recurrent weights": func() error {
			return checkRecurrent("GRU", 2, 3, 1, nil, [][]float64{short, short, short}, nil, nil, nil)
		},
		"biases": func() error {
			return checkRecurrent("GRU", 2, 3, 1, nil, nil, [][]float64{short, short, short}, nil, nil)
		},
		"output head": func() error {
			return checkRecurrent("GRU", 2, 3, 1, nil, nil, nil, short, short)
		},
		"sizes": func() error { return checkRecurrent("GRU", 0, 3, 1, nil, nil, nil, nil, nil) },
	}
	for name, f := range cases {
		if err := f(); err == nil {
			t.Errorf("wrong %s were accepted", name)
		}
	}

	if err := (recurrentFile{hidden: 3, in: 2, out: 1, W: ok, R: ok, B: ok, Wo: ok[:3], Bo: ok[:1]}).checkSizes(3, 3, 2, 1); err == nil {
		t.Error("wrong recurrent sizes were accepted by the reader")
	}
	if err := (recurrentFile{W: make([]float64, 18), R: make([]float64, 27), B: make([]float64, 18), Wo: short, Bo: short}).checkSizes(3, 3, 2, 1); err == nil {
		t.Error("a wrong output head was accepted by the reader")
	}
	if err := requireZero([]float64{0, 1}, "test biases"); err == nil {
		t.Error("nonzero values were accepted where zeros are required")
	}
	if err := requireZero([]float64{0, 0}, "test biases"); err != nil {
		t.Errorf("zeros were rejected: %v", err)
	}
}
