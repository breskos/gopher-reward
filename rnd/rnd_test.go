package rnd

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

func TestConfigChecks(t *testing.T) {
	c, err := Config{}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.Features != 32 || c.UpdateEvery != 128 || c.Epochs != 1 || c.BatchSize != 32 || c.LearningRate != 1e-3 || c.Coef != 1 || c.Clip != 5 || len(c.Hidden) != 2 {
		t.Errorf("defaults %+v", c)
	}
	for name, bad := range map[string]Config{
		"features": {Features: -1},
		"rate":     {LearningRate: -1},
		"rate inf": {LearningRate: math.Inf(1)},
		"coef":     {Coef: -1},
		"clip":     {Clip: -1},
		"batch":    {BatchSize: -2},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := New(0, Config{}); err == nil {
		t.Error("an observation size of 0 was accepted")
	}
	if _, err := New(2, Config{Features: -1}); err == nil {
		t.Error("a bad configuration was accepted")
	}
	if _, err := New(2, Config{Hidden: []int{0}}); err == nil {
		t.Error("a hidden layer of 0 neurons was accepted")
	}
}

// An observation seen many times earns a smaller bonus than one never seen.
func TestTheBonusFallsForFamiliarObservations(t *testing.T) {
	b, err := New(2, Config{UpdateEvery: 32, Epochs: 4, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	familiar := func() []float64 { return []float64{0.1 * rng.NormFloat64(), 0.1 * rng.NormFloat64()} }
	// The mean bonus of the first 31 observations, before the first update,
	// against the mean of the last 100 of 3,000.
	var first, last float64
	for i := range 3000 {
		v, err := b.Observe(familiar())
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case i >= 1 && i < 32:
			first += v / 31
		case i >= 2900:
			last += v / 100
		}
	}
	if b.Updates() == 0 || math.IsNaN(b.Loss()) {
		t.Fatalf("%d updates, loss %v", b.Updates(), b.Loss())
	}
	novel, err := b.Observe([]float64{3, -3})
	if err != nil {
		t.Fatal(err)
	}
	if !(last < first) || !(novel > 3*last) {
		t.Fatalf("bonus first %.3g, familiar after training %.3g, novel %.3g: want the familiar bonus to fall and the novel one to be far above it", first, last, novel)
	}
	if _, err := b.Observe([]float64{1}); err == nil {
		t.Error("an observation of the wrong size was accepted")
	}
}

func TestWrapAddsTheBonus(t *testing.T) {
	g, err := envs.NewSparseGrid(5, 20)
	if err != nil {
		t.Fatal(err)
	}
	b, err := New(2, Config{Coef: 0.5, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	w, err := Wrap(g, b)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	if _, err := w.Reset(rng); err != nil {
		t.Fatal(err)
	}
	total := 0.0
	for {
		st, err := w.Step([]float64{0})
		if err != nil {
			t.Fatal(err)
		}
		total += st.Reward
		if st.Done() {
			break
		}
	}
	if w.Extrinsic != 0 || !(w.Intrinsic > 0) || math.Abs(total-w.Intrinsic) > 1e-12 {
		t.Fatalf("extrinsic %v, intrinsic %v, total %v", w.Extrinsic, w.Intrinsic, total)
	}
	if _, err := w.Step([]float64{0}); err == nil {
		t.Error("a step after the end of the episode was accepted")
	}

	cart, _ := envs.NewCartPole(nil)
	if _, err := Wrap(cart, b); err == nil {
		t.Error("observations of another size were accepted")
	}
	bandit, _ := envs.NewBandit([]float64{0.5}, nil)
	if _, err := Wrap(bandit, b); err == nil {
		t.Error("a discrete observation space was accepted")
	}
	var _ env.Env = w
}

// A constant observation has no spread, and equal bonuses have none either;
// both fall back to a scale of 1.
func TestConstantObservations(t *testing.T) {
	b, err := New(2, Config{UpdateEvery: 1000, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	var first, second float64
	for i := range 3 {
		v, err := b.Observe([]float64{1, 1})
		if err != nil {
			t.Fatal(err)
		}
		if i == 1 {
			first = v
		}
		if i == 2 {
			second = v
		}
	}
	if math.IsNaN(first) || first != second {
		t.Fatalf("bonuses %v and %v of a constant observation", first, second)
	}
}

// A predictor that diverges stops the bonus with an error, and the wrapper
// returns it from Step.
func TestDivergingPredictor(t *testing.T) {
	b, err := New(2, Config{LearningRate: 1e300, UpdateEvery: 1, Seed: 4})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	var last error
	for range 50 {
		if _, last = b.Observe([]float64{rng.NormFloat64(), rng.NormFloat64()}); last != nil {
			break
		}
	}
	if last == nil {
		t.Fatal("a learning rate of 1e300 did not fail")
	}
	g, _ := envs.NewSparseGrid(5, 50)
	b, _ = New(2, Config{LearningRate: 1e300, UpdateEvery: 1, Seed: 4})
	w, _ := Wrap(g, b)
	if _, err := w.Reset(rng); err != nil {
		t.Fatal(err)
	}
	var stepErr error
	for range 49 {
		if _, stepErr = w.Step([]float64{float64(rng.IntN(4))}); stepErr != nil {
			break
		}
	}
	if stepErr == nil {
		t.Fatal("the wrapper did not return the predictor's error")
	}
}

// With DecaySteps the added bonus falls linearly to zero and stays there.
func TestDecayStepsEndsTheBonus(t *testing.T) {
	g, err := envs.NewSparseGrid(5, 50)
	if err != nil {
		t.Fatal(err)
	}
	b, err := New(2, Config{Seed: 5, DecaySteps: 40})
	if err != nil {
		t.Fatal(err)
	}
	w, err := Wrap(g, b)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	if _, err := w.Reset(rng); err != nil {
		t.Fatal(err)
	}
	var early, late float64
	for i := range 80 {
		st, err := w.Step([]float64{float64(rng.IntN(4))})
		if err != nil {
			t.Fatal(err)
		}
		if i < 10 {
			early += st.Reward
		}
		if i >= 40 && st.Reward != 0 && st.Reward != 1 {
			late = st.Reward
		}
		if st.Done() {
			if _, err := w.Reset(rng); err != nil {
				t.Fatal(err)
			}
		}
	}
	if !(early > 0) {
		t.Fatalf("the bonus of the first steps is %v, want positive", early)
	}
	if late != 0 {
		t.Fatalf("after DecaySteps a reward carries a bonus: %v", late)
	}
	if _, err := New(2, Config{DecaySteps: -1}); err == nil {
		t.Fatal("a negative DecaySteps was accepted")
	}
}
