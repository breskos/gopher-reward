package export

import (
	"bytes"
	"math"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// networks returns three networks of different shapes: tanh, layer normalization
// with softmax, and a labelled classifier.
func networks(t *testing.T) map[string]*nn.Network {
	t.Helper()
	mk := func(cfg nn.Config) *nn.Network {
		cfg.Rand = rand.New(rand.NewPCG(3, 4))
		n, err := nn.New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	return map[string]*nn.Network{
		"tanh": tinyNetwork(t),
		"norm-softmax": mk(nn.Config{
			Inputs: 4, Hidden: []int{6, 5}, Outputs: 3,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Softmax, LayerNorm: true,
		}),
		"classifier": mk(nn.Config{
			Inputs: 2, Hidden: []int{3}, Labels: []string{"low", "high"},
			HiddenActivation: nn.Tanh, OutputActivation: nn.Softmax,
		}),
	}
}

// Reading the bytes of Network gives a network that predicts the same outputs,
// up to the float32 precision of the format.
func TestReadNetworkRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	for name, n := range networks(t) {
		var buf bytes.Buffer
		if err := WriteNetwork(&buf, n); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		got, err := ReadNetwork(&buf)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if got.InputSize() != n.InputSize() || got.OutputSize() != n.OutputSize() || len(got.Labels) != len(n.Labels) {
			t.Fatalf("%s: shape %d→%d labels %d, want %d→%d labels %d", name,
				got.InputSize(), got.OutputSize(), len(got.Labels), n.InputSize(), n.OutputSize(), len(n.Labels))
		}
		for range 50 {
			x := make([]float64, n.InputSize())
			for j := range x {
				x[j] = rng.NormFloat64()
			}
			want, _ := n.Predict(x)
			have, err := got.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			for o := range want {
				if math.Abs(want[o]-have[o]) > 1e-5 {
					t.Fatalf("%s: output %d is %v, want %v", name, o, have[o], want[o])
				}
			}
		}
		if len(n.Labels) > 0 {
			x := []float64{0.3, -0.2}
			want, _ := n.Classify(x)
			have, err := got.Classify(x)
			if err != nil {
				t.Fatal(err)
			}
			if have != want {
				t.Fatalf("%s: label %q, want %q", name, have, want)
			}
		}
	}
}

// SaveNetwork and LoadNetwork go through a file.
func TestLoadNetworkReadsTheSavedFile(t *testing.T) {
	n := tinyNetwork(t)
	path := filepath.Join(t.TempDir(), "net.onnx")
	if err := SaveNetwork(path, n); err != nil {
		t.Fatal(err)
	}
	got, err := LoadNetwork(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.InputSize() != 3 || got.OutputSize() != 2 {
		t.Fatalf("shape %d→%d", got.InputSize(), got.OutputSize())
	}
	if _, err := LoadNetwork(filepath.Join(t.TempDir(), "missing.onnx")); err == nil {
		t.Fatal("missing file accepted")
	}
}

// Every truncation of a valid model is rejected with an error, never a panic.
func TestReadNetworkRejectsTruncatedModels(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteNetwork(&buf, tinyNetwork(t)); err != nil {
		t.Fatal(err)
	}
	b := buf.Bytes()
	for cut := range len(b) {
		if _, err := ReadNetwork(bytes.NewReader(b[:cut])); err == nil {
			t.Fatalf("model cut at %d of %d bytes accepted", cut, len(b))
		}
	}
}

// Corrupted bytes give an error or a network, but never a panic.
func TestReadNetworkSurvivesCorruption(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteNetwork(&buf, networks(t)["norm-softmax"]); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(7, 8))
	for range 2000 {
		b := bytes.Clone(buf.Bytes())
		for range 1 + rng.IntN(4) {
			b[rng.IntN(len(b))] = byte(rng.UintN(256))
		}
		_, _ = ReadNetwork(bytes.NewReader(b)) // must not panic
	}
}

func TestReadNetworkRejectsOtherModels(t *testing.T) {
	if _, err := ReadNetwork(bytes.NewReader(nil)); err == nil {
		t.Fatal("empty input accepted")
	}
	if _, err := ReadNetwork(bytes.NewReader([]byte{0xff, 0xff})); err == nil {
		t.Fatal("garbage accepted")
	}
	big := bytes.Repeat([]byte{0}, MaxModelBytes+1)
	if _, err := ReadNetwork(bytes.NewReader(big)); err == nil {
		t.Fatal("model above the size limit accepted")
	}
}
