// Package formattest keeps the stored files of the persistence formats and
// checks that the readers still load them. Every package that writes a file
// (a checkpoint, a saved learner, a transition log, an exported network) has a
// test that reads a file written by an earlier version of the module from its
// testdata/formats directory and compares what it reads with values stored next
// to it. A format change that breaks old files fails that test.
//
// The files are written once per format version, with
//
//	go test ./<package> -run Format -update-formats
//
// and committed. They are not written again for later versions of the module:
// the point is that new code reads old files. A new format version adds new
// files and keeps the old ones as long as the readers support them.
package formattest

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
)

// Update makes Write and Values store the files instead of comparing them.
var Update = flag.Bool("update-formats", false, "write the stored files of the persistence formats instead of reading them")

// Dir is the directory of the stored files, relative to a package's directory.
var Dir = filepath.Join("testdata", "formats")

// TB is the part of testing.TB the helpers use.
type TB interface {
	Helper()
	Fatalf(format string, args ...any)
}

// Path returns the path of the stored file name.
func Path(name string) string { return filepath.Join(Dir, name) }

// Write stores data as the file name when Update is set; otherwise it does
// nothing. It returns the path of the file.
func Write(t TB, name string, data []byte) string {
	t.Helper()
	p := Path(name)
	if *Update {
		if err := os.MkdirAll(Dir, 0o755); err != nil {
			t.Fatalf("formattest: %v", err)
		}
		if err := os.WriteFile(p, data, 0o644); err != nil {
			t.Fatalf("formattest: %v", err)
		}
	}
	return p
}

// Read returns the content of the stored file name.
func Read(t TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(Path(name))
	if err != nil {
		t.Fatalf("formattest: %v; write the stored files with -update-formats", err)
	}
	return b
}

// Values stores got as the file name when Update is set. Otherwise it reads the
// stored values and fails t when their number differs or a value differs from
// got by more than tol relative to the larger of the two magnitudes and 1. The
// tolerance absorbs fused multiply-add differences between platforms.
func Values(t TB, name string, got []float64, tol float64) {
	t.Helper()
	if *Update {
		b, err := json.MarshalIndent(got, "", "  ")
		if err != nil {
			t.Fatalf("formattest: %v", err)
		}
		Write(t, name, b)
		return
	}
	var want []float64
	if err := json.Unmarshal(Read(t, name), &want); err != nil {
		t.Fatalf("formattest: %s: %v", name, err)
	}
	if err := Compare(got, want, tol); err != nil {
		t.Fatalf("formattest: %s: %v", name, err)
	}
}

// Compare returns an error when got and want differ in length or in a value by
// more than tol relative to the larger magnitude, at least 1.
func Compare(got, want []float64, tol float64) error {
	if len(got) != len(want) {
		return fmt.Errorf("%d values, want %d", len(got), len(want))
	}
	for i := range got {
		scale := math.Max(1, math.Max(math.Abs(got[i]), math.Abs(want[i])))
		if !(math.Abs(got[i]-want[i]) <= tol*scale) {
			return fmt.Errorf("value %d is %v, want %v", i, got[i], want[i])
		}
	}
	return nil
}

// Probes are fixed observations for the policies of the stored files, one per
// row, cut to the observation size of the environment by Cut.
var Probes = [][]float64{
	{0.01, -0.02, 0.03, -0.04, 0.05, -0.06},
	{0.5, 0.1, -0.2, 0.3, -0.4, 0.2},
	{-0.3, 0.8, 0.05, -0.6, 0.7, 0.1},
	{0.9, -0.9, 0.4, 0.2, -0.1, -0.5},
}

// Cut returns the probes cut to dim values each.
func Cut(dim int) [][]float64 {
	out := make([][]float64, len(Probes))
	for i, p := range Probes {
		out[i] = p[:dim]
	}
	return out
}

// Outputs applies f to every probe of size dim and concatenates the results.
func Outputs(dim int, f func(obs []float64) []float64) []float64 {
	var out []float64
	for _, p := range Cut(dim) {
		out = append(out, f(p)...)
	}
	return out
}
