package eval

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

func chain(t *testing.T, n int) *envs.Chain {
	t.Helper()
	c, err := envs.NewChain(n, nil)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func right([]float64) []float64 { return []float64{1} }

func TestRunSummary(t *testing.T) {
	c := chain(t, 4)
	s, err := Run(context.Background(), c, right, Config{Episodes: 5, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Returns) != 5 || len(s.Lengths) != 5 || len(s.Running) != 5 {
		t.Fatalf("summary lengths %d, %d, %d", len(s.Returns), len(s.Lengths), len(s.Running))
	}
	for i := range 5 {
		if s.Returns[i] != 1 || s.Lengths[i] != 3 {
			t.Fatalf("episode %d: return %v in %d steps, want 1 in 3", i, s.Returns[i], s.Lengths[i])
		}
	}
	if s.MeanReturn != 1 || s.MeanLength != 3 {
		t.Fatalf("means = %v, %v; want 1, 3", s.MeanReturn, s.MeanLength)
	}
	if math.Abs(s.Running[4]-1) > 1e-12 {
		t.Fatalf("running mean = %v", s.Running[4])
	}
}

func TestRunRunningMean(t *testing.T) {
	// Chain of 2: going left never reaches the goal, so the first episode is
	// truncated after 8 steps with return 0; going right ends it with return 1.
	c := chain(t, 2)
	calls := 0
	policy := func([]float64) []float64 {
		calls++
		if calls <= 8 {
			return []float64{0}
		}
		return []float64{1}
	}
	s, err := Run(context.Background(), c, policy, Config{Episodes: 2, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	if s.Returns[0] != 0 || s.Returns[1] != 1 {
		t.Fatalf("returns = %v", s.Returns)
	}
	if s.Running[0] != 0 || s.Running[1] != 0.5 {
		t.Fatalf("running = %v, want [0 0.5]", s.Running)
	}
}

func TestRunMaxSteps(t *testing.T) {
	c := chain(t, 10)
	left := func([]float64) []float64 { return []float64{0} }
	s, err := Run(context.Background(), c, left, Config{Episodes: 1, Seed: 1, MaxSteps: 4})
	if err != nil {
		t.Fatal(err)
	}
	if s.Lengths[0] != 4 {
		t.Fatalf("episode cut after %d steps, want 4", s.Lengths[0])
	}
}

func TestRunRecordsTransitions(t *testing.T) {
	c := chain(t, 3)
	log, _ := transition.NewLog(100)
	if _, err := Run(context.Background(), c, right, Config{Episodes: 2, Seed: 4, Log: log}); err != nil {
		t.Fatal(err)
	}
	snap := log.Snapshot()
	if len(snap) != 4 {
		t.Fatalf("logged %d transitions, want 4", len(snap))
	}
	if !snap[1].Done || snap[0].Done || snap[0].Probability != 1 {
		t.Fatalf("transitions = %+v", snap[:2])
	}
	if snap[0].NextState[0] != 1 || snap[0].State[0] != 0 {
		t.Fatalf("first transition = %+v", snap[0])
	}
}

func TestRunIsReproducible(t *testing.T) {
	run := func() Summary {
		c := chain(t, 6)
		s, err := Run(context.Background(), c, func(o []float64) []float64 {
			if o[0] < 2 {
				return []float64{1}
			}
			return []float64{0}
		}, Config{Episodes: 20, Seed: 99})
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	a, b := run(), run()
	for i := range a.Lengths {
		if a.Lengths[i] != b.Lengths[i] || a.Returns[i] != b.Returns[i] {
			t.Fatalf("episode %d differs between runs", i)
		}
	}
}

func TestRunErrors(t *testing.T) {
	ctx := context.Background()
	c := chain(t, 3)
	if _, err := Run(ctx, nil, right, Config{Episodes: 1}); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := Run(ctx, c, nil, Config{Episodes: 1}); err == nil {
		t.Error("nil policy accepted")
	}
	if _, err := Run(ctx, c, right, Config{Episodes: 0}); err == nil {
		t.Error("zero episodes accepted")
	}
	if _, err := Run(ctx, c, right, Config{Episodes: 1, MaxSteps: -1}); err == nil {
		t.Error("negative MaxSteps accepted")
	}
	if _, err := Run(ctx, c, func([]float64) []float64 { return []float64{7} }, Config{Episodes: 1}); err == nil {
		t.Error("invalid action accepted")
	}
	bad, _ := transition.NewLog(1)
	cfg := Config{Episodes: 1, Log: bad}
	// A log of a different width rejects the transitions of this chain only
	// after one was stored, so fill it with a transition of another width first.
	_ = bad.Append(transition.Transition{State: []float64{1, 2}, NextState: []float64{1, 2}, Action: []float64{0}, Probability: 1})
	if _, err := Run(ctx, c, right, cfg); err == nil {
		t.Error("log of another width accepted")
	}
}

func TestRunStopsOnCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Run(ctx, chain(t, 3), right, Config{Episodes: 3}); !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want context.Canceled", err)
	}
}

func TestPrequential(t *testing.T) {
	var p Prequential
	if p.Mean() != 0 || p.Count() != 0 {
		t.Fatal("zero value is not empty")
	}
	for _, r := range []float64{1, 0, 1, 1} {
		p.Add(r)
	}
	if p.Count() != 4 || math.Abs(p.Mean()-0.75) > 1e-12 {
		t.Fatalf("count %d, mean %v; want 4, 0.75", p.Count(), p.Mean())
	}
}

// counter remembers how many steps of the episode it has taken: it goes right
// for the first two steps and left afterwards, so it needs Reset to start every
// episode the same.
type counter struct{ steps, resets int }

func (c *counter) Reset() { c.steps, c.resets = 0, c.resets+1 }

func (c *counter) Act([]float64) []float64 {
	c.steps++
	if c.steps <= 2 {
		return []float64{1}
	}
	return []float64{0}
}

func TestRunStatefulResetsEveryEpisode(t *testing.T) {
	c := chain(t, 3)
	p := &counter{}
	s, err := RunStateful(context.Background(), c, p, Config{Episodes: 4, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if p.resets != 4 {
		t.Fatalf("%d resets, want one per episode", p.resets)
	}
	for i, l := range s.Lengths {
		if l != 2 || s.Returns[i] != 1 {
			t.Fatalf("episode %d: return %v in %d steps, want 1 in 2", i, s.Returns[i], l)
		}
	}
	if _, err := RunStateful(context.Background(), c, nil, Config{Episodes: 1}); err == nil {
		t.Fatal("a nil policy was accepted")
	}
	if _, err := RunStateful(context.Background(), nil, p, Config{Episodes: 1}); err == nil {
		t.Fatal("a nil environment was accepted")
	}
}
