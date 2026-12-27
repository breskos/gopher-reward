package export

import (
	"bytes"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

func tinyNetwork(t *testing.T) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{
		Inputs: 3, Hidden: []int{4}, Outputs: 2,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear,
		Rand: rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// Exporting the same network twice gives the same bytes, and the file written
// by SaveNetwork has the same content.
func TestExportIsDeterministic(t *testing.T) {
	n := tinyNetwork(t)
	var a, b bytes.Buffer
	if err := WriteNetwork(&a, n); err != nil {
		t.Fatal(err)
	}
	if err := WriteNetwork(&b, n); err != nil {
		t.Fatal(err)
	}
	if a.Len() == 0 || !bytes.Equal(a.Bytes(), b.Bytes()) {
		t.Fatal("exports differ or are empty")
	}
	path := filepath.Join(t.TempDir(), "net.onnx")
	if err := SaveNetwork(path, n); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, a.Bytes()) {
		t.Fatal("the saved file differs from the writer's output")
	}
}
