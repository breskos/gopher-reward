package export

import (
	"bytes"
	"sort"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredNetworksFormat reads the ONNX files of the networks written by
// this version (see internal/formattest) and compares their outputs on fixed
// inputs with the stored values. The recurrent cells have their own stored
// files, checked against an ONNX runtime, in testdata/recurrent.
func TestStoredNetworksFormat(t *testing.T) {
	nets := networks(t)
	names := make([]string, 0, len(nets))
	for n := range nets {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			file := "network-" + name + ".onnx"
			if *formattest.Update {
				var buf bytes.Buffer
				if err := WriteNetwork(&buf, nets[name]); err != nil {
					t.Fatal(err)
				}
				formattest.Write(t, file, buf.Bytes())
			}
			n, err := ReadNetwork(bytes.NewReader(formattest.Read(t, file)))
			if err != nil {
				t.Fatalf("a stored network no longer reads: %v", err)
			}
			got := formattest.Outputs(nets[name].InputSize(), func(x []float64) []float64 {
				y, err := n.Predict(x)
				if err != nil {
					t.Fatal(err)
				}
				return y
			})
			formattest.Values(t, "network-"+name+".outputs.json", got, 1e-6)
		})
	}
}
