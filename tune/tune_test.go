package tune

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestSpaceCheck(t *testing.T) {
	if err := toySpace.Check(); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]Space{
		"empty":     {},
		"no name":   {Uniform("", 0, 1)},
		"twice":     {Uniform("a", 0, 1), Int("a", 0, 1)},
		"bounds":    {Uniform("a", 1, 0)},
		"infinite":  {Uniform("a", 0, math.Inf(1))},
		"log zero":  {LogUniform("a", 0, 1)},
		"int frac":  {{Name: "a", Kind: KindInt, Low: 0.5, High: 2}},
		"no choice": {Choice("a")},
		"kind":      {{Name: "a", Kind: Kind(9)}},
	} {
		if err := s.Check(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	for k, want := range map[Kind]string{KindUniform: "uniform", KindLogUniform: "log-uniform", KindInt: "int", KindChoice: "choice", Kind(9): "Kind(9)"} {
		if k.String() != want {
			t.Errorf("%d: %q", k, k.String())
		}
	}
}

// Every value a dimension gives is in its range, and the unit map inverts it.
func TestDimValues(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, d := range append(Space{Uniform("p", 2, 2), LogUniform("q", 3, 3)}, toySpace...) {
		for range 1000 {
			v := d.value(rng.Float64())
			switch d.Kind {
			case KindChoice:
				if v < 0 || int(v) >= len(d.Choices) || v != math.Trunc(v) {
					t.Fatalf("%s: index %v", d.Name, v)
				}
			default:
				if v < d.Low || v > d.High || (d.Kind == KindInt && v != math.Trunc(v)) {
					t.Fatalf("%s: %v outside [%v, %v]", d.Name, v, d.Low, d.High)
				}
				if u := d.unit(v); u < 0 || u > 1 {
					t.Fatalf("%s: unit %v", d.Name, u)
				}
			}
		}
	}
	d := LogUniform("lr", 1e-4, 1e-2)
	if u := d.unit(1e-3); math.Abs(u-0.5) > 1e-12 {
		t.Fatalf("unit of the geometric middle: %v", u)
	}
	if v := d.value(2); math.Abs(v-1e-2) > 1e-15 {
		t.Fatalf("a unit above 1 gives %v", v)
	}
}

func TestParams(t *testing.T) {
	p := randomParams(toySpace, rand.New(rand.NewPCG(3, 4)))
	m := p.Map()
	if _, ok := m["N"].(int); !ok {
		t.Errorf("N is %T", m["N"])
	}
	if _, ok := m["Kind"].(string); !ok {
		t.Errorf("Kind is %T", m["Kind"])
	}
	if m["X"].(float64) != p.Float("X") || m["N"].(int) != p.Int("N") || m["Kind"].(string) != p.String("Kind") {
		t.Errorf("map %v", m)
	}
	code := p.GoCode()
	for _, want := range []string{"LearningRate: ", "X: ", "N: ", `Kind: "`} {
		if !strings.Contains(code, want) {
			t.Errorf("Go code %q lacks %q", code, want)
		}
	}
	for name, f := range map[string]func(){
		"missing":    func() { p.Float("nope") },
		"wrong kind": func() { p.Int("X") },
		"not choice": func() { p.String("N") },
	} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s: no panic", name)
				}
			}()
			f()
		}()
	}
}

func TestSearchChecks(t *testing.T) {
	ctx := context.Background()
	if _, err := Search(ctx, Space{}, toy, Config{}); err == nil {
		t.Error("an empty space was accepted")
	}
	if _, err := Search(ctx, toySpace, nil, Config{}); err == nil {
		t.Error("a nil objective was accepted")
	}
	for name, c := range map[string]Config{"trials": {Trials: -1}, "sampler": {Sampler: 7}} {
		if _, err := Search(ctx, toySpace, toy, c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	boom := errors.New("boom")
	if _, err := Search(ctx, toySpace, func(context.Context, *Trial) (float64, error) { return 0, boom }, Config{Trials: 3}); !errors.Is(err, boom) {
		t.Errorf("an objective error: %v", err)
	}
	if _, err := Search(ctx, toySpace, func(context.Context, *Trial) (float64, error) { return math.NaN(), nil }, Config{Trials: 3}); err == nil {
		t.Error("a value that is not a number was accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Search(cancelled, toySpace, toy, Config{Trials: 3}); !errors.Is(err, context.Canceled) {
		t.Errorf("a cancelled context: %v", err)
	}
}

// A search gives the same trials for the same seed, also with trials in
// parallel, and the best trial is the one with the highest value.
func TestSearchIsReproducible(t *testing.T) {
	for _, c := range []Config{{Trials: 40, Seed: 5}, {Trials: 40, Parallel: 4, Seed: 5}, {Trials: 20, Sampler: Random, Seed: 5}} {
		a, err := Search(context.Background(), toySpace, toy, c)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := Search(context.Background(), toySpace, toy, c)
		for i := range a.Trials {
			if a.Trials[i].Value != b.Trials[i].Value || a.Trials[i].ID != i {
				t.Fatalf("%+v: trial %d differs", c, i)
			}
		}
		for _, r := range a.Trials {
			if r.Value > a.Best.Value {
				t.Fatalf("trial %d has %v above the best %v", r.ID, r.Value, a.Best.Value)
			}
		}
		if a.Best.Best().Float("X") != a.Best.Params["X"].(float64) {
			t.Fatal("the best parameters and their map differ")
		}
	}
}

// TPE beats random search on the toy objective for a development seed.
func TestTPEFindsTheToyOptimum(t *testing.T) {
	st, err := Search(context.Background(), toySpace, toy, Config{Trials: 100, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	if st.Best.Value < 0.95 {
		t.Fatalf("TPE reached %.3f of the optimum", st.Best.Value)
	}
}

// The median rule stops trials whose reports are below the median of the
// finished ones; a pruned trial keeps its last report as its value.
func TestPruning(t *testing.T) {
	obj := func(_ context.Context, tr *Trial) (float64, error) {
		x := tr.Params.Float("X")
		for step := 1; step <= 5; step++ {
			if tr.Report(step, x*float64(step)) {
				return math.NaN(), nil // ignored once pruned
			}
		}
		return 5 * x, nil
	}
	st, err := Search(context.Background(), Space{Uniform("X", 0, 1)}, obj, Config{Trials: 30, Sampler: Random, Prune: true, MinTrials: 3, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	pruned := 0
	for _, r := range st.Trials {
		if r.Pruned {
			pruned++
			last := 0
			for s := range r.Reports {
				last = max(last, s)
			}
			if r.Value != r.Reports[last] {
				t.Fatalf("pruned trial %d: value %v, reports %v", r.ID, r.Value, r.Reports)
			}
		}
	}
	if pruned == 0 || pruned == len(st.Trials) {
		t.Fatalf("%d of %d trials pruned", pruned, len(st.Trials))
	}
	// Without pruning Report never stops a trial.
	tr := &Trial{reports: map[int]float64{}}
	if tr.Report(1, 0) {
		t.Fatal("a trial without pruning was stopped")
	}
	// A search that prunes every trial after the first ones has no best.
	all := func(_ context.Context, tr *Trial) (float64, error) {
		tr.Report(1, 0)
		return 1, nil
	}
	if _, err := Search(context.Background(), Space{Uniform("X", 0, 1)}, all, Config{Trials: 5, Prune: true, MinTrials: 1, Seed: 1}); err != nil {
		t.Fatalf("ties at the median are not pruned: %v", err)
	}
	none := func(_ context.Context, tr *Trial) (float64, error) {
		if tr.ID > 0 && tr.Report(1, -1) {
			return 0, nil
		}
		tr.Report(1, 0)
		return 0, nil
	}
	st, err = Search(context.Background(), Space{Uniform("X", 0, 1)}, none, Config{Trials: 4, Prune: true, MinTrials: 1, Seed: 1})
	if err != nil || st.Best.ID != 0 {
		t.Fatalf("best %+v, %v", st, err)
	}
}

func TestWriteJSON(t *testing.T) {
	st, err := Search(context.Background(), toySpace, toy, Config{Trials: 12, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := st.WriteJSON(&buf); err != nil {
		t.Fatal(err)
	}
	var back struct {
		Seed   uint64 `json:"seed"`
		Trials []struct {
			Params map[string]any `json:"params"`
		} `json:"trials"`
		Best struct {
			Value float64 `json:"value"`
		} `json:"best"`
	}
	if err := json.Unmarshal(buf.Bytes(), &back); err != nil {
		t.Fatal(err)
	}
	if len(back.Trials) != 12 || back.Best.Value != st.Best.Value || back.Trials[0].Params["Kind"] == nil {
		t.Fatalf("round trip %+v", back)
	}
	if err := st.WriteJSON(failWriter{}); err == nil {
		t.Error("a write error was not returned")
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

func TestMedianAndParzen(t *testing.T) {
	if median([]float64{3, 1, 2}) != 2 || median([]float64{4, 1, 3, 2}) != 2.5 {
		t.Fatal("median")
	}
	p := newParzen([]float64{0.2, 0.2, 0.9})
	rng := rand.New(rand.NewPCG(1, 1))
	for range 1000 {
		if u := p.sample(rng); u < 0 || u > 1 {
			t.Fatalf("sample %v", u)
		}
	}
	// The density integrates to about 1 on [0, 1].
	sum := 0.0
	for i := range 1000 {
		sum += math.Exp(p.logPdf((float64(i)+0.5)/1000)) / 1000
	}
	if math.Abs(sum-1) > 0.01 {
		t.Fatalf("density integrates to %v", sum)
	}
	// A component far outside falls back to its centre.
	far := parzen{mus: []float64{0.5}, sigmas: []float64{1e-9}}
	far.mus[0] = 5
	if far.sample(rng) != 5 {
		t.Fatal("fallback")
	}
}
