package datagen

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

// notADir returns a path that cannot be a directory: an existing regular file.
func notADir(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "file")
	if err := os.WriteFile(p, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	return p
}

// Every writer reports a failure to create its files instead of ignoring it.
func TestWritersReportFailures(t *testing.T) {
	dir := notADir(t)
	writers := map[string]func(string) error{
		"ad selection":   writeAdSelection,
		"drift":          writeDrift,
		"cart-pole":      writeCartPole,
		"shop":           writeShop,
		"bandit example": writeBanditExample,
	}
	for name, w := range writers {
		if err := w(dir); err == nil {
			t.Errorf("%s: writing into a file path succeeded", name)
		}
	}
}

func TestWriteJSONReportsFailures(t *testing.T) {
	if err := writeJSON(filepath.Join(t.TempDir(), "x.json"), make(chan int)); err == nil {
		t.Error("an unmarshalable value was written")
	}
	if err := writeJSON(filepath.Join(notADir(t), "x.json"), map[string]int{"a": 1}); err == nil {
		t.Error("writing into a file path succeeded")
	}
}

func TestSaveEpisodesReportsFailures(t *testing.T) {
	policy := func([]float64) []float64 { return []float64{1, 0} }
	if err := saveEpisodes(filepath.Join(notADir(t), "e.json"), policy, 0.5, 1, 1); err == nil {
		t.Error("saving episodes into a file path succeeded")
	}
}

// sampleIndex returns the last index when the probabilities sum to less than
// one because of rounding, so it never runs past the end.
func TestSampleIndexRoundingFallback(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	p := []float64{0.2, 0.3} // sums to 0.5
	seen := map[int]bool{}
	for range 1000 {
		seen[sampleIndex(rng, p)] = true
	}
	if !seen[1] {
		t.Fatal("the last index was never returned")
	}
}
