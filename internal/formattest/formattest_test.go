package formattest

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type fakeTB struct{ failed string }

func (f *fakeTB) Helper() {}
func (f *fakeTB) Fatalf(format string, args ...any) {
	if f.failed == "" {
		f.failed = fmt.Sprintf(format, args...)
	}
}

func TestCompare(t *testing.T) {
	if err := Compare([]float64{1, 2000}, []float64{1 + 1e-12, 2000 * (1 + 1e-12)}, 1e-9); err != nil {
		t.Errorf("close values: %v", err)
	}
	if err := Compare([]float64{1}, []float64{1, 2}, 1e-9); err == nil {
		t.Error("different lengths accepted")
	}
	if err := Compare([]float64{1}, []float64{1.1}, 1e-9); err == nil {
		t.Error("different values accepted")
	}
}

func TestWriteReadValues(t *testing.T) {
	old, oldUpdate := Dir, *Update
	t.Cleanup(func() { Dir, *Update = old, oldUpdate })
	Dir = filepath.Join(t.TempDir(), "formats")

	tb := &fakeTB{}
	Read(tb, "missing")
	if !strings.Contains(tb.failed, "update-formats") {
		t.Errorf("missing file: %q", tb.failed)
	}

	*Update = true
	p := Write(t, "a.json", []byte("x"))
	Values(t, "v.json", []float64{1, 2}, 0)
	if b, err := os.ReadFile(p); err != nil || string(b) != "x" {
		t.Fatalf("written %q, %v", b, err)
	}
	*Update = false
	Write(t, "b.json", []byte("y"))
	if _, err := os.Stat(Path("b.json")); err == nil {
		t.Error("Write stored a file without Update")
	}
	if got := Read(t, "a.json"); string(got) != "x" {
		t.Errorf("Read = %q", got)
	}
	Values(t, "v.json", []float64{1, 2}, 0)

	tb = &fakeTB{}
	Values(tb, "v.json", []float64{1, 3}, 0)
	if tb.failed == "" {
		t.Error("different values passed")
	}
	tb = &fakeTB{}
	Values(tb, "a.json", []float64{1}, 0)
	if tb.failed == "" {
		t.Error("a file that is not JSON passed")
	}

	*Update = true
	tb = &fakeTB{}
	Dir = filepath.Join(p, "not-a-dir")
	Write(tb, "c.json", nil)
	if tb.failed == "" {
		t.Error("a directory below a file was accepted")
	}
	tb = &fakeTB{}
	Values(tb, "c.json", []float64{1}, 0)
	if tb.failed == "" {
		t.Error("Values wrote below a file")
	}
}

func TestProbes(t *testing.T) {
	if got := Cut(2); len(got) != len(Probes) || len(got[0]) != 2 {
		t.Fatalf("Cut(2) = %v", got)
	}
	out := Outputs(3, func(obs []float64) []float64 { return []float64{obs[0] + obs[2]} })
	if len(out) != len(Probes) || out[0] != 0.01+0.03 {
		t.Fatalf("Outputs = %v", out)
	}
}
