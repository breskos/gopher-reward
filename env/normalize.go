package env

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

// ObsStats holds the running mean and variance of observations, one value per
// element. It is updated with Welford's method, so the values stay accurate over
// long runs, and two statistics can be merged, which is how the statistics of
// several parallel environments become one.
//
// An ObsStats is not safe for concurrent use. Give every goroutine its own, and
// merge them at a point where the goroutines wait for each other.
type ObsStats struct {
	count  int64
	mean   []float64
	m2     []float64 // sum of squared deviations from the mean, per element
	frozen bool
}

// NewObsStats returns empty statistics for observations of size dim.
func NewObsStats(dim int) (*ObsStats, error) {
	if dim < 1 {
		return nil, fmt.Errorf("env: observation statistics need at least one element, got %d", dim)
	}
	return &ObsStats{mean: make([]float64, dim), m2: make([]float64, dim)}, nil
}

// Dim returns the number of elements per observation.
func (s *ObsStats) Dim() int { return len(s.mean) }

// Count returns the number of observations the statistics hold.
func (s *ObsStats) Count() int64 { return s.count }

// Frozen reports whether the statistics stop learning: a frozen statistic
// normalizes but does not change. Serving freezes the statistics it loaded.
func (s *ObsStats) Frozen() bool { return s.frozen }

// Freeze stops the statistics from learning from further observations.
func (s *ObsStats) Freeze() { s.frozen = true }

// Thaw lets the statistics learn again.
func (s *ObsStats) Thaw() { s.frozen = false }

// Add updates the statistics with one observation. A frozen statistic ignores it.
func (s *ObsStats) Add(obs []float64) error {
	if len(obs) != len(s.mean) {
		return fmt.Errorf("env: observation has %d elements, the statistics hold %d", len(obs), len(s.mean))
	}
	for _, v := range obs {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("env: observation element %v is not finite; statistics need finite values", v)
		}
	}
	if s.frozen {
		return nil
	}
	s.count++
	n := float64(s.count)
	for i, v := range obs {
		delta := v - s.mean[i]
		s.mean[i] += delta / n
		s.m2[i] += delta * (v - s.mean[i])
	}
	return nil
}

// Merge adds the observations of other to s, as if they had been added to s
// directly: the means and the sums of squares combine exactly (the parallel
// algorithm of Chan, Golub and LeVeque). other is not changed.
func (s *ObsStats) Merge(other *ObsStats) error {
	if other == nil {
		return errors.New("env: nothing to merge; pass the statistics of another environment")
	}
	if other.Dim() != s.Dim() {
		return fmt.Errorf("env: cannot merge statistics of size %d into size %d", other.Dim(), s.Dim())
	}
	if other.count == 0 {
		return nil
	}
	if s.count == 0 {
		s.count = other.count
		copy(s.mean, other.mean)
		copy(s.m2, other.m2)
		return nil
	}
	na, nb := float64(s.count), float64(other.count)
	n := na + nb
	for i := range s.mean {
		delta := other.mean[i] - s.mean[i]
		s.mean[i] += delta * nb / n
		s.m2[i] += other.m2[i] + delta*delta*na*nb/n
	}
	s.count += other.count
	return nil
}

// Mean returns the running mean of every element.
func (s *ObsStats) Mean() []float64 { return append([]float64(nil), s.mean...) }

// Std returns the running standard deviation of every element. With fewer than
// two observations, or for an element that never changes, it is 1, so that the
// normalization leaves those values centred but unscaled.
func (s *ObsStats) Std() []float64 {
	out := make([]float64, len(s.mean))
	for i := range out {
		out[i] = s.stdAt(i)
	}
	return out
}

// stdAt is the standard deviation of element i, as Std reports it, without
// allocating.
func (s *ObsStats) stdAt(i int) float64 {
	if s.count < 2 || s.m2[i] == 0 {
		return 1
	}
	return math.Sqrt(s.m2[i] / float64(s.count))
}

// normalizeInto writes (obs - mean) / std, clipped to ±clip, into out.
func (s *ObsStats) normalizeInto(out, obs []float64, clip float64) {
	for i, v := range obs {
		z := (v - s.mean[i]) / (s.stdAt(i) + normEps)
		out[i] = math.Max(-clip, math.Min(clip, z))
	}
}

const normEps = 1e-8

// obsStatsJSON is the saved form of the statistics. Version is 1.
type obsStatsJSON struct {
	Version int       `json:"version"`
	Count   int64     `json:"count"`
	Mean    []float64 `json:"mean"`
	M2      []float64 `json:"m2"`
}

// Write writes the statistics as versioned JSON. A frozen state is not saved; the
// loader decides whether to freeze.
func (s *ObsStats) Write(w io.Writer) error {
	enc := json.NewEncoder(w)
	return enc.Encode(obsStatsJSON{Version: 1, Count: s.count, Mean: s.mean, M2: s.m2})
}

// ReadObsStats reads statistics written by [ObsStats.Write]. It checks the version,
// the sizes and that every value is finite, and returns an error for anything else.
func ReadObsStats(r io.Reader) (*ObsStats, error) {
	var v obsStatsJSON
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&v); err != nil {
		return nil, fmt.Errorf("env: observation statistics: %w", err)
	}
	if v.Version != 1 {
		return nil, fmt.Errorf("env: observation statistics version %d is not supported; this library reads version 1", v.Version)
	}
	if v.Count < 0 {
		return nil, fmt.Errorf("env: observation statistics count %d is negative", v.Count)
	}
	if len(v.Mean) == 0 || len(v.Mean) != len(v.M2) {
		return nil, fmt.Errorf("env: observation statistics have %d means and %d sums of squares; they must match and be non-empty", len(v.Mean), len(v.M2))
	}
	for i := range v.Mean {
		if math.IsNaN(v.Mean[i]) || math.IsInf(v.Mean[i], 0) || math.IsNaN(v.M2[i]) || math.IsInf(v.M2[i], 0) || v.M2[i] < 0 {
			return nil, fmt.Errorf("env: observation statistics element %d is not a finite mean with a non-negative sum of squares", i)
		}
	}
	return &ObsStats{count: v.Count, mean: v.Mean, m2: v.M2}, nil
}

// NormalizeObs wraps e so that its observations are centred and scaled by the
// statistics s, and clipped to ±clip. Zero clip selects 10. While s is not frozen,
// every observation the wrapper returns is also added to s, so the statistics
// follow the data the environment produces. The observation space is the box
// [-clip, clip] in every element; e must have a Box observation space.
//
// The statistics belong to one environment at a time. Parallel environments
// each get their own, and their statistics are merged with [ObsStats.Merge].
func NormalizeObs(e Env, s *ObsStats, clip float64) (Env, error) {
	if e == nil {
		return nil, errors.New("env: NormalizeObs needs an environment; pass the one whose observations to normalize")
	}
	if s == nil {
		return nil, errors.New("env: NormalizeObs needs statistics; create them with NewObsStats, or load them with LoadObsStats")
	}
	if clip == 0 {
		clip = 10
	}
	if !(clip > 0) || math.IsInf(clip, 0) {
		return nil, fmt.Errorf("env: NormalizeObs clip must be positive and finite, got %v; 10 is the usual choice", clip)
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("env: NormalizeObs needs a Box observation space, got %T; normalization works on vectors", e.ObservationSpace())
	}
	if box.Dim() != s.Dim() {
		return nil, fmt.Errorf("env: the statistics hold %d elements, the observations have %d", s.Dim(), box.Dim())
	}
	low := make([]float64, box.Dim())
	high := make([]float64, box.Dim())
	for i := range low {
		low[i], high[i] = -clip, clip
	}
	out, err := space.NewBox(low, high)
	if err != nil {
		return nil, fmt.Errorf("env: NormalizeObs observation space: %w", err)
	}
	return &normalizeObs{inner: e, stats: s, clip: clip, to: out}, nil
}

type normalizeObs struct {
	inner Env
	stats *ObsStats
	clip  float64
	to    space.Box
}

func (n *normalizeObs) ObservationSpace() space.Space { return n.to }
func (n *normalizeObs) ActionSpace() space.Space      { return n.inner.ActionSpace() }

func (n *normalizeObs) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := n.inner.Reset(rng)
	if err != nil {
		return nil, err
	}
	return n.normalize(obs)
}

func (n *normalizeObs) Step(action []float64) (Step, error) {
	st, err := n.inner.Step(action)
	if err != nil {
		return st, err
	}
	st.Observation, err = n.normalize(st.Observation)
	return st, err
}

func (n *normalizeObs) normalize(obs []float64) ([]float64, error) {
	if err := n.stats.Add(obs); err != nil {
		return nil, err
	}
	out := make([]float64, len(obs))
	n.stats.normalizeInto(out, obs, n.clip)
	return out, nil
}
