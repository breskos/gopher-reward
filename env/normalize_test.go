package env

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/space"
)

// seqEnv returns the observations it was given, one per call, for testing the
// wrapper.
type seqEnv struct {
	obs      [][]float64
	i        int
	obsSpace space.Space
	resetErr error
	stepErr  error
}

func (e *seqEnv) ObservationSpace() space.Space { return e.obsSpace }
func (e *seqEnv) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(2)
	return d
}

func (e *seqEnv) Reset(_ *rand.Rand) ([]float64, error) {
	if e.resetErr != nil {
		return nil, e.resetErr
	}
	e.i = 0
	return e.obs[0], nil
}

func (e *seqEnv) Step(_ []float64) (Step, error) {
	if e.stepErr != nil {
		return Step{}, e.stepErr
	}
	e.i++
	return Step{Observation: e.obs[e.i%len(e.obs)]}, nil
}

func boxOf(t *testing.T, dim int) space.Box {
	t.Helper()
	low := make([]float64, dim)
	high := make([]float64, dim)
	for i := range low {
		low[i], high[i] = -1000, 1000
	}
	b, err := space.NewBox(low, high)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestNewObsStatsNeedsAnElement(t *testing.T) {
	if _, err := NewObsStats(0); err == nil {
		t.Fatal("zero elements accepted")
	}
	s, err := NewObsStats(3)
	if err != nil || s.Dim() != 3 || s.Count() != 0 || s.Frozen() {
		t.Fatalf("new statistics: %v, %v", s, err)
	}
}

func TestRunningStatsMatchTheBatchValues(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	const n, dim = 2000, 3
	s, _ := NewObsStats(dim)
	data := make([][]float64, n)
	for i := range data {
		data[i] = []float64{10 + 3*rng.NormFloat64(), -5 + rng.NormFloat64(), 0.5 * rng.Float64()}
		if err := s.Add(data[i]); err != nil {
			t.Fatal(err)
		}
	}
	mean := s.Mean()
	std := s.Std()
	for d := 0; d < dim; d++ {
		sum := 0.0
		for _, x := range data {
			sum += x[d]
		}
		m := sum / n
		ss := 0.0
		for _, x := range data {
			ss += (x[d] - m) * (x[d] - m)
		}
		if math.Abs(mean[d]-m) > 1e-9 || math.Abs(std[d]-math.Sqrt(ss/n)) > 1e-9 {
			t.Fatalf("element %d: mean %v std %v, batch %v and %v", d, mean[d], std[d], m, math.Sqrt(ss/n))
		}
	}
	if s.Count() != n {
		t.Fatalf("count %d, want %d", s.Count(), n)
	}
}

func TestStdIsOneWhereItIsNotDefined(t *testing.T) {
	s, _ := NewObsStats(2)
	for _, v := range s.Std() {
		if v != 1 {
			t.Fatalf("std of empty statistics %v, want 1", v)
		}
	}
	_ = s.Add([]float64{4, 7})
	for _, v := range s.Std() {
		if v != 1 {
			t.Fatalf("std with one observation %v, want 1", v)
		}
	}
	_ = s.Add([]float64{4, 9})
	std := s.Std()
	if std[0] != 1 {
		t.Fatalf("constant element std %v, want 1", std[0])
	}
	if math.Abs(std[1]-1) > 1e-12 {
		t.Fatalf("std of 7 and 9 is 1 (population), got %v", std[1])
	}
}

func TestAddRejectsWrongSizesAndNonFinite(t *testing.T) {
	s, _ := NewObsStats(2)
	if err := s.Add([]float64{1}); err == nil || !strings.Contains(err.Error(), "has 1 elements") {
		t.Errorf("wrong size accepted: %v", err)
	}
	if err := s.Add([]float64{1, math.NaN()}); err == nil || !strings.Contains(err.Error(), "not finite") {
		t.Errorf("NaN accepted: %v", err)
	}
	if err := s.Add([]float64{math.Inf(-1), 1}); err == nil {
		t.Error("-Inf accepted")
	}
	if s.Count() != 0 {
		t.Fatalf("rejected observations were counted: %d", s.Count())
	}
}

func TestFrozenStatisticsDoNotLearn(t *testing.T) {
	s, _ := NewObsStats(1)
	_ = s.Add([]float64{1})
	s.Freeze()
	if !s.Frozen() {
		t.Fatal("not frozen after Freeze")
	}
	if err := s.Add([]float64{100}); err != nil {
		t.Fatal(err)
	}
	if s.Count() != 1 || s.Mean()[0] != 1 {
		t.Fatalf("frozen statistics learned: count %d mean %v", s.Count(), s.Mean())
	}
	s.Thaw()
	_ = s.Add([]float64{100})
	if s.Count() != 2 {
		t.Fatalf("thawed statistics did not learn: count %d", s.Count())
	}
}

func TestMergeEqualsAddingTheObservations(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	all, _ := NewObsStats(2)
	a, _ := NewObsStats(2)
	b, _ := NewObsStats(2)
	for i := 0; i < 500; i++ {
		x := []float64{rng.NormFloat64() * 5, 2 + rng.Float64()}
		_ = all.Add(x)
		if i%3 == 0 {
			_ = a.Add(x)
		} else {
			_ = b.Add(x)
		}
	}
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	if a.Count() != all.Count() {
		t.Fatalf("merged count %d, want %d", a.Count(), all.Count())
	}
	for d := 0; d < 2; d++ {
		if math.Abs(a.Mean()[d]-all.Mean()[d]) > 1e-9 || math.Abs(a.Std()[d]-all.Std()[d]) > 1e-9 {
			t.Fatalf("element %d differs after merge: mean %v vs %v, std %v vs %v", d, a.Mean()[d], all.Mean()[d], a.Std()[d], all.Std()[d])
		}
	}
}

func TestMergeWithEmptyStatistics(t *testing.T) {
	a, _ := NewObsStats(1)
	b, _ := NewObsStats(1)
	_ = b.Add([]float64{3})
	_ = b.Add([]float64{5})
	if err := a.Merge(b); err != nil {
		t.Fatal(err)
	}
	if a.Count() != 2 || a.Mean()[0] != 4 {
		t.Fatalf("merge into empty: count %d mean %v", a.Count(), a.Mean())
	}
	empty, _ := NewObsStats(1)
	if err := a.Merge(empty); err != nil || a.Count() != 2 {
		t.Fatalf("merge of empty changed the statistics: %v, count %d", err, a.Count())
	}
	if err := a.Merge(nil); err == nil {
		t.Error("merge of nil accepted")
	}
	other, _ := NewObsStats(2)
	if err := a.Merge(other); err == nil || !strings.Contains(err.Error(), "size") {
		t.Errorf("merge of a different size accepted: %v", err)
	}
}

func TestSaveAndLoadKeepTheStatistics(t *testing.T) {
	s, _ := NewObsStats(2)
	_ = s.Add([]float64{1, -2})
	_ = s.Add([]float64{3, 4})
	var buf bytes.Buffer
	if err := s.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadObsStats(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if back.Count() != s.Count() || back.Mean()[0] != s.Mean()[0] || back.Std()[1] != s.Std()[1] {
		t.Fatal("loaded statistics differ from the saved ones")
	}
	if back.Frozen() {
		t.Fatal("loaded statistics are frozen; the loader decides that")
	}
}

func TestLoadRejectsBadStatistics(t *testing.T) {
	cases := map[string]string{
		"not json":       `{`,
		"unknown field":  `{"version":1,"count":1,"mean":[0],"m2":[0],"extra":1}`,
		"wrong version":  `{"version":2,"count":1,"mean":[0],"m2":[0]}`,
		"negative count": `{"version":1,"count":-1,"mean":[0],"m2":[0]}`,
		"no elements":    `{"version":1,"count":1,"mean":[],"m2":[]}`,
		"sizes differ":   `{"version":1,"count":1,"mean":[0,1],"m2":[0]}`,
		"negative m2":    `{"version":1,"count":1,"mean":[0],"m2":[-1]}`,
	}
	for name, in := range cases {
		if _, err := ReadObsStats(strings.NewReader(in)); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestNormalizeObsChecksItsArguments(t *testing.T) {
	stats, _ := NewObsStats(2)
	box := &seqEnv{obs: [][]float64{{0, 0}}, obsSpace: boxOf(t, 2)}
	disc, _ := space.NewDiscrete(3)
	discrete := &seqEnv{obs: [][]float64{{0}}, obsSpace: disc}
	wrongDim, _ := NewObsStats(3)
	cases := []struct {
		name string
		e    Env
		s    *ObsStats
		clip float64
		want string
	}{
		{"no environment", nil, stats, 0, "needs an environment"},
		{"no statistics", box, nil, 0, "needs statistics"},
		{"negative clip", box, stats, -1, "clip must be positive"},
		{"infinite clip", box, stats, math.Inf(1), "clip must be positive"},
		{"discrete observations", discrete, stats, 0, "Box observation space"},
		{"size mismatch", box, wrongDim, 0, "statistics hold 3"},
	}
	for _, c := range cases {
		_, err := NormalizeObs(c.e, c.s, c.clip)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one containing %q", c.name, err, c.want)
		}
	}
}

func TestNormalizeObsCentresScalesAndClips(t *testing.T) {
	stats, _ := NewObsStats(1)
	inner := &seqEnv{obs: [][]float64{{1000}, {1000}, {3000}}, obsSpace: boxOf(t, 1)}
	e, err := NormalizeObs(inner, stats, 5)
	if err != nil {
		t.Fatal(err)
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok || box.Low()[0] != -5 || box.High()[0] != 5 {
		t.Fatalf("observation space %v, want the box [-5, 5]", e.ObservationSpace())
	}
	obs, err := e.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	// one observation, std 1: the value is 0 after centring
	if math.Abs(obs[0]) > 1e-12 {
		t.Fatalf("first observation normalized to %v, want 0", obs[0])
	}
	st, err := e.Step([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	// two observations 1000 and 1000: mean 1000, std 1 -> 0 again
	if math.Abs(st.Observation[0]) > 1e-12 {
		t.Fatalf("second observation normalized to %v, want 0", st.Observation[0])
	}
	st, err = e.Step([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	// three observations: mean 1667, std ~943; 3000 is about 1.4 std above -> inside the clip
	if st.Observation[0] <= 0 || st.Observation[0] > 5 {
		t.Fatalf("third observation normalized to %v", st.Observation[0])
	}
	if stats.Count() != 3 {
		t.Fatalf("statistics counted %d observations, want 3", stats.Count())
	}
}

func TestNormalizeObsClipsOutliers(t *testing.T) {
	// the observation is added before it is normalized, so a few values would
	// let the outlier set its own scale; a broad base shows the clip
	stats, _ := NewObsStats(1)
	for i := 0; i < 1000; i++ {
		_ = stats.Add([]float64{float64(i % 2)})
	}
	inner := &seqEnv{obs: [][]float64{{1000}}, obsSpace: boxOf(t, 1)}
	e, _ := NormalizeObs(inner, stats, 0)
	obs, err := e.Reset(nil)
	if err != nil {
		t.Fatal(err)
	}
	if obs[0] != 10 {
		t.Fatalf("outlier normalized to %v, want the default clip 10", obs[0])
	}
}

func TestFrozenWrapperDoesNotChangeTheStatistics(t *testing.T) {
	stats, _ := NewObsStats(1)
	_ = stats.Add([]float64{2})
	_ = stats.Add([]float64{4})
	stats.Freeze()
	inner := &seqEnv{obs: [][]float64{{100}, {200}}, obsSpace: boxOf(t, 1)}
	e, _ := NormalizeObs(inner, stats, 10)
	if _, err := e.Reset(nil); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
	if stats.Count() != 2 {
		t.Fatalf("frozen statistics counted %d, want 2", stats.Count())
	}
	if mean := stats.Mean()[0]; mean != 3 {
		t.Fatalf("frozen mean moved to %v", mean)
	}
}

func TestNormalizeObsReturnsTheErrorsOfTheEnvironment(t *testing.T) {
	stats, _ := NewObsStats(1)
	boom := errors.New("sensor offline")
	inner := &seqEnv{obs: [][]float64{{1}}, obsSpace: boxOf(t, 1), resetErr: boom}
	e, _ := NormalizeObs(inner, stats, 0)
	if _, err := e.Reset(nil); !errors.Is(err, boom) {
		t.Fatalf("reset error %v, want the environment's", err)
	}
	inner.resetErr = nil
	inner.stepErr = boom
	if _, err := e.Step([]float64{0}); !errors.Is(err, boom) {
		t.Fatalf("step error %v, want the environment's", err)
	}
	inner.stepErr = nil
	nan := &seqEnv{obs: [][]float64{{math.NaN()}}, obsSpace: boxOf(t, 1)}
	bad, _ := NormalizeObs(nan, stats, 0)
	if _, err := bad.Reset(nil); err == nil {
		t.Fatal("a NaN observation was normalized")
	}
	if _, err := bad.Step([]float64{0}); err == nil {
		t.Fatal("a NaN step observation was normalized")
	}
}

func TestNormalizeObsPassesTheActionSpaceThrough(t *testing.T) {
	stats, _ := NewObsStats(1)
	inner := &seqEnv{obs: [][]float64{{1}}, obsSpace: boxOf(t, 1)}
	e, _ := NormalizeObs(inner, stats, 0)
	if e.ActionSpace().Dim() != inner.ActionSpace().Dim() {
		t.Fatal("action space changed")
	}
}
