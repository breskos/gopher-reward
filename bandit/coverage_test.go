package bandit

import (
	"bytes"
	"strings"
	"testing"
)

func TestPickTakesTheLastActionWhenProbabilitiesFallShort(t *testing.T) {
	probs := []float64{0.2, 0.3} // sums to 0.5: a draw above it falls through
	if c := pick(probs, 0.1); c.Action != 0 || c.Probability != 0.2 {
		t.Fatalf("pick(0.1) = %+v", c)
	}
	if c := pick(probs, 0.9); c.Action != 1 || c.Probability != 0.3 {
		t.Fatalf("pick(0.9) = %+v, want the last action", c)
	}
}

func TestContextSizeIsCheckedEverywhere(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 3, Seed: 1}
	eg, err := NewEpsilonGreedy(cfg, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	lu, err := NewLinUCB(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	th, err := NewThompson(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	short := []float64{1}
	if _, err := eg.Estimate(short); err == nil {
		t.Error("epsilon-greedy estimate accepted a short context")
	}
	if _, err := eg.Act(short); err == nil {
		t.Error("epsilon-greedy act accepted a short context")
	}
	if _, err := lu.Act(short); err == nil {
		t.Error("LinUCB act accepted a short context")
	}
	if _, err := lu.Bounds(short); err == nil {
		t.Error("LinUCB bounds accepted a short context")
	}
	if _, err := th.Act(short); err == nil {
		t.Error("Thompson act accepted a short context")
	}
	if _, err := th.Probabilities(short); err == nil {
		t.Error("Thompson probabilities accepted a short context")
	}
	if _, err := lu.Estimate(short); err == nil {
		t.Error("LinUCB estimate accepted a short context")
	}
}

func TestLoadRejectsCorruptedLearners(t *testing.T) {
	if _, err := Read(strings.NewReader("not json")); err == nil {
		t.Error("garbage accepted")
	}
	lu, err := NewLinUCB(Config{Actions: 2, Dim: 3, Seed: 1}, 1)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := Write(&buf, lu); err != nil {
		t.Fatal(err)
	}
	broken := strings.Replace(buf.String(), `"dim":3,"param"`, `"dim":5,"param"`, 1)
	if broken == buf.String() {
		t.Fatalf("no dimension field found in %s", buf.String())
	}
	if _, err := Read(strings.NewReader(broken)); err == nil {
		t.Error("learner with a mismatched dimension accepted")
	}
}
