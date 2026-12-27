package sac

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
)

// quantileLoss is the value of quantileGrad alone, for the finite differences.
func quantileLoss(y, atoms []float64) float64 {
	return quantileGrad(y, atoms, make([]float64, len(y)))
}

func TestQuantileGradMatchesFiniteDifferences(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for range 50 {
		M, J := 1+rng.IntN(6), 1+rng.IntN(8)
		y := make([]float64, M)
		atoms := make([]float64, J)
		for m := range y {
			y[m] = 4 * rng.NormFloat64()
		}
		for j := range atoms {
			atoms[j] = 4 * rng.NormFloat64()
		}
		dz := make([]float64, M)
		loss := quantileGrad(y, atoms, dz)
		const h = 1e-6
		for m := range y {
			up := append([]float64(nil), y...)
			up[m] += h
			down := append([]float64(nil), y...)
			down[m] -= h
			num := (quantileLoss(up, atoms) - quantileLoss(down, atoms)) / (2 * h)
			if math.Abs(num-dz[m]) > 1e-5*(1+math.Abs(num)) {
				t.Fatalf("quantile %d of %d: gradient %g, finite difference %g", m, M, dz[m], num)
			}
		}
		if !(loss >= 0) {
			t.Fatalf("loss %g is negative", loss)
		}
	}
}

func TestQuantileGradIsZeroAtTheAtoms(t *testing.T) {
	// A single quantile with the atoms all equal to it sits at the minimum.
	dz := make([]float64, 1)
	loss := quantileGrad([]float64{2}, []float64{2, 2, 2}, dz)
	if loss != 0 || dz[0] != 0 {
		t.Fatalf("loss %g gradient %g at the minimum, want 0 and 0", loss, dz[0])
	}
}

func TestHuberMatchesItsDefinition(t *testing.T) {
	for _, c := range []struct{ u, want float64 }{
		{0, 0}, {0.5, 0.125}, {-0.5, 0.125}, {1, 0.5}, {2, 1.5}, {-3, 2.5},
	} {
		if got := huber(c.u); math.Abs(got-c.want) > 1e-12 {
			t.Errorf("huber(%g) = %g, want %g", c.u, got, c.want)
		}
	}
}

func TestEnsembleConfigDefaultsAndChecks(t *testing.T) {
	ok := []struct {
		name string
		cfg  Config
		want Config
	}{
		{"classic", Config{}, Config{Critics: 2}},
		{"tqc defaults", Config{Quantiles: 25}, Config{Quantiles: 25, Critics: 5, Drop: 2}},
		{"tqc explicit", Config{Quantiles: 10, Critics: 3, Drop: 1}, Config{Quantiles: 10, Critics: 3, Drop: 1}},
		{"crossq", Config{CrossQ: true}, Config{CrossQ: true, Critics: 2}},
		{"redq defaults", Config{REDQ: true}, Config{REDQ: true, Critics: 10, Subset: 2}},
		{"redq explicit", Config{REDQ: true, Critics: 4, Subset: 4}, Config{REDQ: true, Critics: 4, Subset: 4}},
	}
	for _, c := range ok {
		got, err := c.cfg.withEnsemble()
		if err != nil {
			t.Errorf("%s: unexpected error %v", c.name, err)
			continue
		}
		if got.Critics != c.want.Critics || got.Quantiles != c.want.Quantiles ||
			got.Drop != c.want.Drop || got.CrossQ != c.want.CrossQ || got.Subset != c.want.Subset {
			t.Errorf("%s: got critics %d quantiles %d drop %d crossq %v, want %d %d %d %v", c.name,
				got.Critics, got.Quantiles, got.Drop, got.CrossQ,
				c.want.Critics, c.want.Quantiles, c.want.Drop, c.want.CrossQ)
		}
	}
	bad := []struct {
		name string
		cfg  Config
	}{
		{"negative", Config{Critics: -1}},
		{"drop without quantiles", Config{Drop: 1}},
		{"three scalar critics", Config{Critics: 3}},
		{"one tqc critic", Config{Quantiles: 5, Critics: 1}},
		{"drop reaches quantiles", Config{Quantiles: 4, Drop: 4}},
		{"subset without redq", Config{Subset: 2}},
		{"negative subset", Config{REDQ: true, Subset: -1}},
		{"redq with quantiles", Config{REDQ: true, Quantiles: 5}},
		{"redq with crossq", Config{REDQ: true, CrossQ: true}},
		{"one redq critic", Config{REDQ: true, Critics: 1, Subset: 1}},
		{"subset above critics", Config{REDQ: true, Critics: 3, Subset: 4}},
	}
	for _, c := range bad {
		if _, err := c.cfg.withEnsemble(); err == nil {
			t.Errorf("%s: no error", c.name)
		}
	}
}

func TestTrainWithTQCAndCrossQLearns(t *testing.T) {
	variants := map[string]Config{
		"tqc":    {Critics: 3, Quantiles: 5, Drop: 1},
		"crossq": {CrossQ: true},
		"redq":   {REDQ: true, Critics: 4, UpdatesPerStep: 2},
	}
	for name, v := range variants {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		cfg := v
		cfg.TotalSteps = 1200
		cfg.Warmup = 200
		cfg.BatchSize = 32
		cfg.BufferSize = 2000
		cfg.Hidden = []int{16}
		cfg.Seed = 7
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if res.Updates == 0 || res.Steps != cfg.TotalSteps {
			t.Fatalf("%s: %d updates, %d steps", name, res.Updates, res.Steps)
		}
		if math.IsNaN(res.Alpha) || math.IsInf(res.Alpha, 0) {
			t.Fatalf("%s: alpha %g", name, res.Alpha)
		}
		for _, r := range res.Returns {
			if math.IsNaN(r) || math.IsInf(r, 0) {
				t.Fatalf("%s: return %g", name, r)
			}
		}
		act := Deterministic(res)(make([]float64, 3))
		if len(act) != 1 || math.IsNaN(act[0]) {
			t.Fatalf("%s: action %v", name, act)
		}
	}
}

func TestTrainWithTQCIsReproducible(t *testing.T) {
	run := func() []float64 {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, Config{
			TotalSteps: 600, Warmup: 150, BatchSize: 32, BufferSize: 1000,
			Hidden: []int{16}, Critics: 2, Quantiles: 4, Drop: 1, Seed: 9,
		})
		if err != nil {
			t.Fatal(err)
		}
		return res.Returns
	}
	a, b := run(), run()
	if len(a) == 0 || len(a) != len(b) {
		t.Fatalf("runs differ in length: %d and %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("episode %d differs: %g and %g", i, a[i], b[i])
		}
	}
}

func TestTrainRejectsBadEnsembleConfig(t *testing.T) {
	e, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), e, Config{TotalSteps: 10, Drop: 2}); err == nil {
		t.Fatal("Drop without Quantiles accepted")
	}
}

// The subset of a REDQ target holds Subset distinct critics, and over many
// draws every critic is drawn.
func TestREDQSubsetIsRandomAndDistinct(t *testing.T) {
	cfg, err := Config{REDQ: true, Critics: 5, Subset: 2}.withEnsemble()
	if err != nil {
		t.Fatal(err)
	}
	e := &ensemble{subset: cfg.Subset, perm: make([]int, cfg.Critics), sub: make([]*nn.Network, cfg.Subset), rng: rand.New(rand.NewPCG(1, 2))}
	tgt := make([]*nn.Network, cfg.Critics)
	index := map[*nn.Network]int{}
	for i := range tgt {
		tgt[i] = &nn.Network{}
		index[tgt[i]] = i
	}
	seen := make([]int, cfg.Critics)
	for range 200 {
		sub := e.targetSubset(tgt)
		if len(sub) != 2 || sub[0] == sub[1] {
			t.Fatalf("subset %v is not two distinct critics", sub)
		}
		for _, c := range sub {
			seen[index[c]]++
		}
	}
	for i, n := range seen {
		if n < 40 {
			t.Errorf("critic %d drawn %d times of 400, want about 80", i, n)
		}
	}
	all := (&ensemble{}).targetSubset(tgt)
	if len(all) != len(tgt) {
		t.Errorf("without REDQ the target takes %d critics, want all %d", len(all), len(tgt))
	}
}
