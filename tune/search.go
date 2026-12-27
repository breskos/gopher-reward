package tune

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"sort"
	"sync"

	"github.com/breskos/gopher-reward/internal/cfgerr"
)

// Sampler chooses the parameters of new trials.
type Sampler int

const (
	// TPE is the tree-structured Parzen estimator (Bergstra et al. 2011): the
	// finished trials are split into the best 15 % (at most 25) and the rest, a kernel
	// density is fitted to each, per parameter, and of 24 candidates drawn from
	// the density of the best the one with the highest ratio of the two
	// densities is taken. The first Startup trials are random.
	TPE Sampler = iota
	// Random draws every parameter independently from its range.
	Random
)

// Config configures a search. Zero fields take the defaults given below.
type Config struct {
	// Trials is the number of trials. Default 100.
	Trials int
	// Parallel is the number of trials run at once. Default 1.
	Parallel int
	// Sampler chooses new parameters. Default TPE.
	Sampler Sampler
	// Startup is the number of random trials before TPE starts. Default 10.
	Startup int
	// Prune turns on the median rule: a trial whose report at a step is below
	// the median of the reports of the finished trials at that step is
	// stopped. It needs at least MinTrials finished trials with a report at
	// that step. Default off, MinTrials 5.
	Prune     bool
	MinTrials int
	// Seed makes the search reproducible.
	Seed uint64
}

func (c Config) withDefaults() (Config, error) {
	def := func(v *int, d int) {
		if *v == 0 {
			*v = d
		}
	}
	def(&c.Trials, 100)
	def(&c.Parallel, 1)
	def(&c.Startup, 10)
	def(&c.MinTrials, 5)
	switch {
	case c.Trials < 1 || c.Parallel < 1 || c.Startup < 1 || c.MinTrials < 1:
		return c, errors.New("tune: Trials, Parallel, Startup and MinTrials must be positive; 0 takes the defaults")
	case c.Sampler != TPE && c.Sampler != Random:
		return c, fmt.Errorf("tune: unknown sampler %d", c.Sampler)
	}
	return c, nil
}

// Trial is a trial while it runs: its parameters and the reports for pruning.
type Trial struct {
	// ID is the number of the trial, from 0.
	ID     int
	Params Params
	// Seed is a seed for the trial's own randomness, derived from the search's
	// seed and ID.
	Seed    uint64
	reports map[int]float64
	prune   func(step int, value float64) bool
}

// Report records an intermediate value at a step, for example the return
// after a number of training steps, and says whether the trial should stop.
// After true the objective should return; its return value is then ignored
// and the trial is recorded as pruned. Without Config.Prune it is always
// false. Steps must be the same in every trial for the median to compare
// them.
func (t *Trial) Report(step int, value float64) bool {
	t.reports[step] = value
	return t.prune != nil && t.prune(step, value)
}

// Objective runs one trial and returns its value, which the search maximizes.
type Objective func(ctx context.Context, t *Trial) (float64, error)

// Result is one finished trial.
type Result struct {
	ID     int            `json:"id"`
	Params map[string]any `json:"params"`
	// Value is the objective's value; for a pruned trial, its last report.
	Value  float64 `json:"value"`
	Pruned bool    `json:"pruned,omitempty"`
	// Reports are the intermediate values by step.
	Reports map[int]float64 `json:"reports,omitempty"`
	params  Params
}

// Best returns the parameters of the result, for Float, Int, String and
// GoCode.
func (r Result) Best() Params { return r.params }

// Study is the outcome of a search.
type Study struct {
	Space  Space    `json:"-"`
	Seed   uint64   `json:"seed"`
	Trials []Result `json:"trials"`
	// Best is the trial with the highest value among those not pruned.
	Best Result `json:"best"`
}

// Write writes the study as indented JSON.
func (s *Study) Write(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(s); err != nil {
		return fmt.Errorf("tune: %w", err)
	}
	return nil
}

// Search runs the trials and returns the study. A trial whose objective
// returns an error stops the search with that error; a value that is not a
// finite number is an error too.
func Search(ctx context.Context, space Space, objective Objective, cfg Config) (*Study, error) {
	if err := space.Check(); err != nil {
		return nil, err
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if objective == nil {
		return nil, errors.New("tune: nil objective")
	}
	st := &Study{Space: space, Seed: cfg.Seed}
	for start := 0; start < cfg.Trials; start += cfg.Parallel {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		n := min(cfg.Parallel, cfg.Trials-start)
		// The round sees only the trials finished before it.
		done := st.Trials
		trials := make([]*Trial, n)
		for i := range trials {
			id := start + i
			rng := rand.New(rand.NewPCG(cfg.Seed, uint64(id)+1))
			var p Params
			if cfg.Sampler == Random || countFinished(done) < cfg.Startup {
				p = randomParams(space, rng)
			} else {
				p = tpeParams(space, done, rng)
			}
			t := &Trial{ID: id, Params: p, Seed: rng.Uint64(), reports: map[int]float64{}}
			if cfg.Prune {
				t.prune = medianRule(done, cfg.MinTrials)
			}
			trials[i] = t
		}
		results := make([]Result, n)
		errs := make([]error, n)
		var wg sync.WaitGroup
		for i, t := range trials {
			wg.Add(1)
			go func() {
				defer wg.Done()
				results[i], errs[i] = run(ctx, objective, t)
			}()
		}
		wg.Wait()
		for i, err := range errs {
			if err != nil {
				return nil, fmt.Errorf("tune: trial %d: %w", trials[i].ID, err)
			}
		}
		st.Trials = append(st.Trials, results...)
	}
	// The first round has no finished trials to prune against, so at least
	// one trial is not pruned.
	best := 0
	for i, r := range st.Trials {
		if !r.Pruned && r.Value > st.Trials[best].Value {
			best = i
		}
	}
	st.Best = st.Trials[best]
	return st, nil
}

func run(ctx context.Context, objective Objective, t *Trial) (Result, error) {
	pruned := false
	inner := t.prune
	if inner != nil {
		t.prune = func(step int, v float64) bool {
			if inner(step, v) {
				pruned = true
			}
			return pruned
		}
	}
	v, err := objective(ctx, t)
	if err != nil {
		return Result{}, err
	}
	r := Result{ID: t.ID, Params: t.Params.Map(), params: t.Params, Reports: t.reports, Pruned: pruned}
	if pruned {
		last := -1
		for step := range t.reports {
			last = max(last, step)
		}
		r.Value = t.reports[last]
		return r, nil
	}
	if math.IsNaN(v) || math.IsInf(v, 0) {
		return Result{}, fmt.Errorf("value %v is not a finite number", v)
	}
	r.Value = v
	return r, nil
}

func countFinished(done []Result) int {
	n := 0
	for _, r := range done {
		if !r.Pruned {
			n++
		}
	}
	return n
}

// medianRule returns the pruning test of a trial against the finished trials.
func medianRule(done []Result, minTrials int) func(step int, value float64) bool {
	return func(step int, value float64) bool {
		var at []float64
		for _, r := range done {
			if v, ok := r.Reports[step]; ok && !r.Pruned {
				at = append(at, v)
			}
		}
		return len(at) >= minTrials && value < median(at)
	}
}

func randomParams(space Space, rng *rand.Rand) Params {
	p := Params{space: space, values: make(map[string]float64, len(space))}
	for _, d := range space {
		p.values[d.Name] = d.value(rng.Float64())
	}
	return p
}

// tpeCandidates is the number of candidates drawn from the density of the best
// trials for each parameter.
const tpeCandidates = 24

// tpeGamma is the share of the finished trials that counts as the best, at
// most 25 trials.
const tpeGamma = 0.15

// tpeParams draws parameters by the tree-structured Parzen estimator, one
// parameter at a time.
func tpeParams(space Space, done []Result, rng *rand.Rand) Params {
	var fin []Result
	for _, r := range done {
		if !r.Pruned {
			fin = append(fin, r)
		}
	}
	sort.SliceStable(fin, func(i, j int) bool { return fin[i].Value > fin[j].Value })
	nGood := max(1, min(25, int(math.Ceil(tpeGamma*float64(len(fin))))))
	good, bad := fin[:nGood], fin[nGood:]
	p := Params{space: space, values: make(map[string]float64, len(space))}
	for _, d := range space {
		if d.Kind == KindChoice {
			p.values[d.Name] = tpeChoice(d, good, bad, rng)
			continue
		}
		l, g := newParzen(units(d, good)), newParzen(units(d, bad))
		best, bestScore := 0.0, math.Inf(-1)
		for range tpeCandidates {
			u := l.sample(rng)
			if s := l.logPdf(u) - g.logPdf(u); s > bestScore {
				best, bestScore = u, s
			}
		}
		p.values[d.Name] = d.value(best)
	}
	return p
}

func units(d Dim, rs []Result) []float64 {
	out := make([]float64, len(rs))
	for i, r := range rs {
		out[i] = d.unit(r.params.values[d.Name])
	}
	return out
}

// parzen is a kernel density on [0, 1] in the form of the original estimator:
// a Gaussian at every point whose width is the larger gap to its neighbours,
// within [1/min(100, n+1), 1], and a prior Gaussian at 0.5 with width 1, all
// with the same weight and truncated to [0, 1].
type parzen struct{ mus, sigmas []float64 }

func newParzen(points []float64) parzen {
	mus := append([]float64{0.5}, points...)
	sort.Float64s(mus)
	n := len(mus)
	sigmas := make([]float64, n)
	lo := 1 / math.Min(100, float64(len(points)+1))
	for i := range mus {
		left, right := mus[i], 1-mus[i]
		if i > 0 {
			left = mus[i] - mus[i-1]
		}
		if i < n-1 {
			right = mus[i+1] - mus[i]
		}
		sigmas[i] = math.Min(1, math.Max(lo, math.Max(left, right)))
	}
	// The prior keeps the width of the whole interval.
	for i, m := range mus {
		if m == 0.5 {
			sigmas[i] = 1
			break
		}
	}
	return parzen{mus: mus, sigmas: sigmas}
}

// sample draws from the mixture; a draw outside [0, 1] is drawn again.
func (p parzen) sample(rng *rand.Rand) float64 {
	k := rng.IntN(len(p.mus))
	for range 100 {
		if u := p.mus[k] + p.sigmas[k]*rng.NormFloat64(); u >= 0 && u <= 1 {
			return u
		}
	}
	return p.mus[k]
}

// logPdf returns the log density of the truncated mixture at u.
func (p parzen) logPdf(u float64) float64 {
	sum := 0.0
	for i, m := range p.mus {
		s := p.sigmas[i]
		z := (u - m) / s
		mass := 0.5 * (math.Erf((1-m)/(s*math.Sqrt2)) - math.Erf(-m/(s*math.Sqrt2)))
		sum += math.Exp(-0.5*z*z) / (s * math.Sqrt(2*math.Pi) * mass)
	}
	return math.Log(sum / float64(len(p.mus)))
}

// tpeChoice draws a choice with a probability in proportion to its smoothed
// share among the best trials divided by its share among the rest. Unlike
// numbers, where the best of 24 candidates is taken, a choice is drawn, so a
// choice that the first trials judged badly is still tried now and then.
func tpeChoice(d Dim, good, bad []Result, rng *rand.Rand) float64 {
	k := len(d.Choices)
	share := func(rs []Result) []float64 {
		c := make([]float64, k)
		for i := range c {
			c[i] = 1
		}
		for _, r := range rs {
			c[int(r.params.values[d.Name])]++
		}
		for i := range c {
			c[i] /= float64(len(rs) + k)
		}
		return c
	}
	g, b := share(good), share(bad)
	w := make([]float64, k)
	total := 0.0
	for i := range w {
		w[i] = g[i] / b[i]
		total += w[i]
	}
	u := rng.Float64() * total
	for i, v := range w {
		if u < v {
			return float64(i)
		}
		u -= v
	}
	return float64(k - 1)
}
