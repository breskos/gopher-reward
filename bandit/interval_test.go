package bandit

import (
	"math"
	"math/rand/v2"
	"testing"
)

// pricing is the synthetic pricing task of the tests and the gate: a price x in
// [0, 10] sells with probability 1/(1 + exp((x − 4)/0.8)) and then earns x.
type pricing struct{ rng *rand.Rand }

func (pricing) expected(x float64) float64 { return x / (1 + math.Exp((x-4)/0.8)) }

func (p pricing) draw(x float64) float64 {
	if p.rng.Float64() < 1/(1+math.Exp((x-4)/0.8)) {
		return x
	}
	return 0
}

// optimum returns the best expected reward of the pricing task.
func (p pricing) optimum() float64 {
	best := 0.0
	for x := 0.0; x <= 10; x += 1e-4 {
		best = math.Max(best, p.expected(x))
	}
	return best
}

// playPricing runs the bandit for the rounds and returns its regret against
// the optimum, in expected rewards.
func playPricing(b *Interval, rounds int, seed uint64) (float64, error) {
	task := pricing{rng: rand.New(rand.NewPCG(seed, 77))}
	best := task.optimum()
	regret := 0.0
	for range rounds {
		c := b.Act()
		regret += best - task.expected(c.Action)
		if err := b.Update(c.Action, task.draw(c.Action)); err != nil {
			return 0, err
		}
	}
	return regret, nil
}

func TestIntervalConfigChecks(t *testing.T) {
	c, err := IntervalConfig{Low: 0, High: 1}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.Leaves != 1 || c.SplitAfter != 32 || c.MaxDepth != 12 || c.Alpha != 1 || c.Epsilon != 0 {
		t.Errorf("defaults %+v", c)
	}
	for name, bad := range map[string]IntervalConfig{
		"empty":    {Low: 1, High: 1},
		"infinite": {Low: 0, High: math.Inf(1)},
		"leaves":   {Low: 0, High: 1, Leaves: -1},
		"depth":    {Low: 0, High: 1, MaxDepth: -1},
		"alpha":    {Low: 0, High: 1, Alpha: -1},
		"epsilon":  {Low: 0, High: 1, Epsilon: 1.5},
	} {
		if _, err := NewInterval(bad); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestIntervalActsInsideAndReportsTheDensity(t *testing.T) {
	b, err := NewInterval(IntervalConfig{Low: -2, High: 2, Leaves: 4, SplitAfter: -1, Epsilon: 0.2, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 400 {
		c := b.Act()
		if c.Action < c.Low || c.Action >= c.High || c.Low < -2 || c.High > 2 {
			t.Fatalf("action %v outside its leaf [%v, %v)", c.Action, c.Low, c.High)
		}
		w := c.High - c.Low
		if math.Abs(c.Density-c.Probability/w) > 1e-12 {
			t.Fatalf("density %v, probability %v, width %v", c.Density, c.Probability, w)
		}
		// The leaf with the highest bound has (1 − ε) + ε·¼, the others ε·¼.
		if math.Abs(c.Probability-0.05) > 1e-12 && math.Abs(c.Probability-0.85) > 1e-12 {
			t.Fatalf("probability %v, want 0.05 or 0.85", c.Probability)
		}
		if err := b.Update(c.Action, float64(i%3)); err != nil {
			t.Fatal(err)
		}
	}
	if len(b.Leaves()) != 4 {
		t.Fatalf("a fixed grid has %d leaves, want 4", len(b.Leaves()))
	}
	if err := b.Update(3, 1); err == nil {
		t.Error("an action outside the interval was accepted")
	}
	if err := b.Update(0, math.NaN()); err == nil {
		t.Error("a reward that is not a number was accepted")
	}
}

// A leaf splits after SplitAfter rewards, the halves keep the samples that
// fall in them, and the depth limit stops the splitting.
func TestIntervalSplitsAndKeepsTheSamples(t *testing.T) {
	b, err := NewInterval(IntervalConfig{Low: 0, High: 1, SplitAfter: 4, MaxDepth: 2})
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []float64{0.1, 0.2, 0.3, 0.9} {
		if err := b.Update(x, x); err != nil {
			t.Fatal(err)
		}
	}
	// Four samples split [0, 1]; the left half holds three and the right one.
	got := b.Leaves()
	if len(got) != 2 || got[0] != [2]float64{0, 0.5} || got[1] != [2]float64{0.5, 1} {
		t.Fatalf("leaves %v", got)
	}
	if b.leaves[0].n != 3 || math.Abs(b.leaves[0].sum-0.6) > 1e-12 || b.leaves[1].n != 1 {
		t.Fatalf("left %d samples (sum %v), right %d", b.leaves[0].n, b.leaves[0].sum, b.leaves[1].n)
	}
	// Two more on the left split it into quarters; quarters are at the limit.
	for range 40 {
		if err := b.Update(0.05, 1); err != nil {
			t.Fatal(err)
		}
	}
	if got := b.Leaves(); len(got) != 3 || got[0] != [2]float64{0, 0.25} {
		t.Fatalf("after more samples on the left: %v", got)
	}
	x, mean := b.Best()
	if x != 0.125 || !(mean > 0.9) {
		t.Fatalf("best %v with mean %v, want the first quarter", x, mean)
	}
	empty, _ := NewInterval(IntervalConfig{Low: 0, High: 4})
	if x, m := empty.Best(); x != 2 || m != 0 {
		t.Fatalf("best without rewards %v, %v", x, m)
	}
}

// A split whose half already holds enough samples splits that half again.
func TestIntervalSplitsAgainWhenAHalfIsFull(t *testing.T) {
	b, err := NewInterval(IntervalConfig{Low: 0, High: 1, SplitAfter: 2})
	if err != nil {
		t.Fatal(err)
	}
	mustUpdate(t, b.Update(0.01, 1))
	mustUpdate(t, b.Update(0.02, 1))
	if len(b.Leaves()) < 3 {
		t.Fatalf("leaves %v, want the full half split again", b.Leaves())
	}
}

// The adaptive partition finds a good price: its regret over 5,000 rounds is a
// small part of a uniform choice's.
func TestIntervalLearnsThePrice(t *testing.T) {
	b, err := NewInterval(IntervalConfig{Low: 0, High: 10, Alpha: 4, Seed: 9})
	if err != nil {
		t.Fatal(err)
	}
	regret, err := playPricing(b, 5000, 9)
	if err != nil {
		t.Fatal(err)
	}
	task := pricing{}
	uniform := 0.0
	for x := 0.0; x < 10; x += 0.001 {
		uniform += (task.optimum() - task.expected(x)) * 0.001 / 10
	}
	if regret > 0.2*uniform*5000 {
		t.Fatalf("regret %.0f, uniform play %.0f", regret, uniform*5000)
	}
}
