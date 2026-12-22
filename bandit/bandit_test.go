package bandit

import (
	"math"
	"math/rand/v2"
	"testing"
)

func newAll(t *testing.T, cfg Config) map[string]Learner {
	t.Helper()
	eg, err := NewEpsilonGreedy(cfg, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	ucb, err := NewLinUCB(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	ts, err := NewThompson(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	return map[string]Learner{"epsilon-greedy": eg, "linucb": ucb, "thompson": ts}
}

func TestConfigValidation(t *testing.T) {
	bad := []Config{
		{Actions: 0, Dim: 2},
		{Actions: 2, Dim: 0},
		{Actions: 2, Dim: 2, Lambda: -1},
	}
	for _, cfg := range bad {
		if _, err := NewEpsilonGreedy(cfg, 0.1); err == nil {
			t.Errorf("config %+v accepted", cfg)
		}
	}
	if _, err := NewEpsilonGreedy(Config{Actions: 2, Dim: 2}, -0.1); err == nil {
		t.Error("negative epsilon accepted")
	}
	if _, err := NewEpsilonGreedy(Config{Actions: 2, Dim: 2}, 1.1); err == nil {
		t.Error("epsilon above one accepted")
	}
	if _, err := NewEpsilonGreedy(Config{Actions: 2, Dim: 2}, math.NaN()); err == nil {
		t.Error("NaN epsilon accepted")
	}
	if _, err := NewLinUCB(Config{Actions: 2, Dim: 2}, -1); err == nil {
		t.Error("negative alpha accepted")
	}
	if _, err := NewThompson(Config{Actions: 2, Dim: 2}, 0); err == nil {
		t.Error("zero scale accepted")
	}
	if _, err := NewThompson(Config{Actions: 2, Dim: 2}, math.Inf(1)); err == nil {
		t.Error("infinite scale accepted")
	}
}

func TestAccessorsAndDefaults(t *testing.T) {
	cfg := Config{Actions: 3, Dim: 2}
	eg, _ := NewEpsilonGreedy(cfg, 0.25)
	if eg.Epsilon() != 0.25 || eg.Actions() != 3 {
		t.Fatalf("epsilon %v, actions %d", eg.Epsilon(), eg.Actions())
	}
	ucb, _ := NewLinUCB(cfg, 2)
	if ucb.Alpha() != 2 {
		t.Fatalf("alpha %v", ucb.Alpha())
	}
	ts, _ := NewThompson(cfg, 0.5)
	if ts.Scale() != 0.5 {
		t.Fatalf("scale %v", ts.Scale())
	}
	if n, err := eg.Count(0); err != nil || n != 0 {
		t.Fatalf("Count = %d, %v", n, err)
	}
	if _, err := eg.Count(3); err == nil {
		t.Fatal("Count of an action out of range accepted")
	}
}

func TestInputValidationForAllLearners(t *testing.T) {
	for name, l := range newAll(t, Config{Actions: 2, Dim: 2}) {
		if _, err := l.Act([]float64{1}); err == nil {
			t.Errorf("%s: Act with wrong length accepted", name)
		}
		if _, err := l.Act([]float64{math.NaN(), 0}); err == nil {
			t.Errorf("%s: Act with NaN accepted", name)
		}
		if _, err := l.Probabilities([]float64{0, math.Inf(1)}); err == nil {
			t.Errorf("%s: Probabilities with infinity accepted", name)
		}
		if err := l.Update([]float64{1, 0}, 2, 1); err == nil {
			t.Errorf("%s: Update with action 2 accepted", name)
		}
		if err := l.Update([]float64{1, 0}, -1, 1); err == nil {
			t.Errorf("%s: Update with negative action accepted", name)
		}
		if err := l.Update([]float64{1, 0}, 0, math.NaN()); err == nil {
			t.Errorf("%s: Update with NaN reward accepted", name)
		}
	}
}

func TestProbabilitiesAreDistributions(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	for name, l := range newAll(t, Config{Actions: 4, Dim: 3, Seed: 9}) {
		for range 30 {
			x := []float64{rng.NormFloat64(), rng.NormFloat64(), 1}
			a := rng.IntN(4)
			if err := l.Update(x, a, rng.Float64()); err != nil {
				t.Fatal(err)
			}
			p, err := l.Probabilities(x)
			if err != nil {
				t.Fatal(err)
			}
			sum := 0.0
			for _, v := range p {
				if v < 0 || v > 1 {
					t.Fatalf("%s: probability %v outside [0, 1]", name, v)
				}
				sum += v
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Fatalf("%s: probabilities sum to %v", name, sum)
			}
		}
	}
}

func TestChoiceProbabilityMatchesDistribution(t *testing.T) {
	for name, l := range newAll(t, Config{Actions: 3, Dim: 2, Seed: 4}) {
		x := []float64{0.3, 1}
		_ = l.Update(x, 1, 1)
		p, err := l.Probabilities(x)
		if err != nil {
			t.Fatal(err)
		}
		c, err := l.Act(x)
		if err != nil {
			t.Fatal(err)
		}
		if c.Action < 0 || c.Action >= 3 {
			t.Fatalf("%s: action %d", name, c.Action)
		}
		if c.Probability <= 0 || c.Probability > 1 {
			t.Fatalf("%s: chosen probability %v", name, c.Probability)
		}
		if name != "thompson" && c.Probability != p[c.Action] {
			t.Fatalf("%s: Act probability %v, Probabilities %v", name, c.Probability, p[c.Action])
		}
	}
}

func TestEpsilonGreedyProbabilities(t *testing.T) {
	e, _ := NewEpsilonGreedy(Config{Actions: 4, Dim: 1}, 0.2)
	x := []float64{1}
	// Teach action 2 that it pays most.
	for range 10 {
		_ = e.Update(x, 2, 5)
		_ = e.Update(x, 0, 1)
	}
	p, err := e.Probabilities(x)
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{0.05, 0.05, 0.85, 0.05}
	for a := range want {
		if math.Abs(p[a]-want[a]) > 1e-12 {
			t.Fatalf("probabilities = %v, want %v", p, want)
		}
	}
	c, _ := e.Act(x)
	if math.Abs(c.Probability-want[c.Action]) > 1e-12 {
		t.Fatalf("Act probability %v for action %d, want %v", c.Probability, c.Action, want[c.Action])
	}
}

func TestEpsilonGreedyWithZeroEpsilonIsGreedy(t *testing.T) {
	e, _ := NewEpsilonGreedy(Config{Actions: 3, Dim: 1}, 0)
	x := []float64{1}
	_ = e.Update(x, 1, 2)
	for range 50 {
		c, _ := e.Act(x)
		if c.Action != 1 || c.Probability != 1 {
			t.Fatalf("greedy choice %+v", c)
		}
	}
}

func TestLinUCBIsDeterministicAndOptimistic(t *testing.T) {
	u, _ := NewLinUCB(Config{Actions: 2, Dim: 1}, 1)
	x := []float64{1}
	// Nothing is known: both bounds equal, the first action wins the tie.
	b, err := u.Bounds(x)
	if err != nil {
		t.Fatal(err)
	}
	if b[0] != b[1] {
		t.Fatalf("bounds %v differ before any data", b)
	}
	c, _ := u.Act(x)
	if c.Action != 0 || c.Probability != 1 {
		t.Fatalf("first choice %+v", c)
	}
	p, _ := u.Probabilities(x)
	if p[0] != 1 || p[1] != 0 {
		t.Fatalf("probabilities %v", p)
	}
	// After learning action 0 is worth 1 and action 1 nothing, action 0 keeps
	// its bound and the untried action 1 gets a bonus, so it is explored.
	for range 200 {
		_ = u.Update(x, 0, 1)
	}
	b, _ = u.Bounds(x)
	if b[0] < 1 {
		t.Fatalf("bound of the known action %v below its mean", b[0])
	}
}

func TestThompsonProbabilityFloor(t *testing.T) {
	ts, _ := NewThompson(Config{Actions: 2, Dim: 1, Seed: 7}, 0.01)
	x := []float64{1}
	for range 500 {
		_ = ts.Update(x, 0, 10)
		_ = ts.Update(x, 1, -10)
	}
	p, err := ts.Probabilities(x)
	if err != nil {
		t.Fatal(err)
	}
	if p[1] <= 0 {
		t.Fatalf("probability of a losing action is %v, must stay positive", p[1])
	}
	if p[0] < 0.99 {
		t.Fatalf("winning action probability %v, want about 1", p[0])
	}
}

func TestLearnersAreReproducible(t *testing.T) {
	run := func() []int {
		ts, _ := NewThompson(Config{Actions: 3, Dim: 2, Seed: 11}, 1)
		eg, _ := NewEpsilonGreedy(Config{Actions: 3, Dim: 2, Seed: 11}, 0.3)
		var out []int
		rng := rand.New(rand.NewPCG(5, 5))
		for range 100 {
			x := []float64{rng.NormFloat64(), 1}
			for _, l := range []Learner{ts, eg} {
				c, err := l.Act(x)
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, c.Action)
				_ = l.Update(x, c.Action, float64(c.Action))
			}
		}
		return out
	}
	a, b := run(), run()
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("choice %d differs between identical runs", i)
		}
	}
}

func TestUpdateCountsPerAction(t *testing.T) {
	ts, _ := NewThompson(Config{Actions: 2, Dim: 1}, 1)
	_ = ts.Update([]float64{1}, 1, 0)
	_ = ts.Update([]float64{1}, 1, 0)
	if n, _ := ts.Count(1); n != 2 {
		t.Fatalf("Count(1) = %d", n)
	}
	if n, _ := ts.Count(0); n != 0 {
		t.Fatalf("Count(0) = %d", n)
	}
	if len(ts.Coefficients()) != 2 {
		t.Fatal("one coefficient vector per action expected")
	}
	est, err := ts.Estimate([]float64{1})
	if err != nil || len(est) != 2 {
		t.Fatalf("Estimate = %v, %v", est, err)
	}
}
