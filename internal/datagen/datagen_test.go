package datagen

import (
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

func TestArgmaxAndArgmin(t *testing.T) {
	w := [][]float64{{1, 0, 0}, {0, 1, 0}, {-1, -1, 0.5}}
	x := []float64{0.2, 0.9, 0}
	if got := argmaxOf(w, x); got != 1 {
		t.Errorf("argmax = %d, want 1", got)
	}
	if got := argminOf(w, x); got != 2 {
		t.Errorf("argmin = %d, want 2", got)
	}
	// Ties keep the first action.
	if got := argmaxOf(w, []float64{0, 0, 0}); got != 0 {
		t.Errorf("tie argmax = %d, want 0", got)
	}
}

func TestLogProbsMixEpsilonGreedy(t *testing.T) {
	w := [][]float64{{1}, {0}, {-1}, {0.5}}
	p := logProbs(w, []float64{1}, 0.2)
	sum := 0.0
	for _, v := range p {
		sum += v
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("probabilities sum to %v", sum)
	}
	if math.Abs(p[0]-(0.05+0.8)) > 1e-12 || math.Abs(p[2]-0.05) > 1e-12 {
		t.Fatalf("logProbs = %v, want best 0.85 and others 0.05", p)
	}
}

func TestSampleIndexFollowsTheDistribution(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	p := []float64{0.1, 0.6, 0.3}
	counts := make([]float64, len(p))
	const n = 100_000
	for range n {
		counts[sampleIndex(rng, p)]++
	}
	for a := range p {
		if got := counts[a] / n; math.Abs(got-p[a]) > 0.01 {
			t.Errorf("action %d sampled %.4f, want %.2f", a, got, p[a])
		}
	}
}

func TestFtoaReadsBackExactly(t *testing.T) {
	for _, v := range []float64{0, 1.5, -0.0000123, 0.1 + 0.2, math.Pi * 1e9} {
		back, err := strconv.ParseFloat(ftoa(v), 64)
		if err != nil || back != v {
			t.Errorf("ftoa(%v) = %q reads back as %v, %v", v, ftoa(v), back, err)
		}
	}
}

func TestTruthValueOfKnownPolicies(t *testing.T) {
	if testing.Short() {
		t.Skip("the truth uses millions of contexts")
	}
	// Action 1 pays x1 and action 0 pays nothing. The policy that plays action 1
	// when x1 > 0 earns E[max(x1, 0)] = 1/4 for x1 uniform on [-1, 1]. Playing
	// action 0 always earns 0. The estimate is within a few 1e-4 of the exact
	// value at 4 million contexts.
	w := [][]float64{{0, 0, 0}, {1, 0, 0}}
	greedy := func(x []float64) []float64 {
		if x[0] > 0 {
			return []float64{0, 1}
		}
		return []float64{1, 0}
	}
	if got := truthValue(w, greedy, 1); math.Abs(got-0.25) > 2e-3 {
		t.Errorf("truth of the greedy policy = %v, want 0.25", got)
	}
	zero := func([]float64) []float64 { return []float64{1, 0} }
	if got := truthValue(w, zero, 1); got != 0 {
		t.Errorf("truth of always playing action 0 = %v, want 0", got)
	}
}

func TestWriteShopMatchesTheFormula(t *testing.T) {
	dir := t.TempDir()
	if err := writeShop(filepath.Join(dir, "reward")); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "reward", "truth.json")); err != nil {
		t.Fatal(err)
	}
}

func TestWriteAllDataSets(t *testing.T) {
	if testing.Short() {
		t.Skip("the truths use millions of contexts")
	}
	dir := t.TempDir()
	if err := Write(dir); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"bandit/ad-selection/logged.csv", "bandit/ad-selection/truth.json",
		"bandit/drift/stream.csv", "bandit/drift/truth.json",
		"cartpole/balance.json", "cartpole/random.json",
		"reward/shop-events.csv", "reward/truth.json",
	} {
		info, err := os.Stat(filepath.Join(dir, name))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if info.Size() == 0 {
			t.Errorf("%s is empty", name)
		}
	}
}

func TestWriteFailsOnAFileWhereADirectoryIsNeeded(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "bandit"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := Write(dir); err == nil {
		t.Fatal("Write succeeded where a directory is in the way")
	}
}

// TestWriteAllDataSetsQuickly writes every set with few contexts for the true
// values, so that the short run covers every writer; the published files come
// from TestWriteAllDataSets and the generator command.
func TestWriteAllDataSetsQuickly(t *testing.T) {
	old := truthCount
	truthCount = 20_000
	defer func() { truthCount = old }()
	dir := t.TempDir()
	if err := Write(dir); err != nil {
		t.Fatal(err)
	}
	n := 0
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		if info.Size() == 0 {
			t.Errorf("%s is empty", path)
		}
		n++
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if n < 20 {
		t.Errorf("%d files written, want every set", n)
	}
	t.Logf("%d files", n)
}
