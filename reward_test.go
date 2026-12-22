package reward

import (
	"math"
	"testing"
)

func TestFuncScores(t *testing.T) {
	f := Func(func(c Context) float64 { return float64(len(c.State)) })
	if got := f.Score(Context{State: []float64{1, 2}}); got != 2 {
		t.Fatalf("Score = %v, want 2", got)
	}
}

func TestNewSumValidation(t *testing.T) {
	one := Func(func(Context) float64 { return 1 })
	cases := map[string][]Term{
		"no terms":                 nil,
		"empty name":               {{Name: "", Weight: 1, Reward: one}},
		"duplicate":                {{Name: "a", Weight: 1, Reward: one}, {Name: "a", Weight: 2, Reward: one}},
		"nil reward":               {{Name: "a", Weight: 1}},
		"nan weight":               {{Name: "a", Weight: math.NaN(), Reward: one}},
		"inf weight":               {{Name: "a", Weight: math.Inf(1), Reward: one}},
		"negative infinite weight": {{Name: "a", Weight: math.Inf(-1), Reward: one}},
	}
	for name, terms := range cases {
		if _, err := NewSum(terms...); err == nil {
			t.Errorf("%s: NewSum returned no error", name)
		}
	}
}

func TestSumBreakdown(t *testing.T) {
	progress := Func(func(c Context) float64 { return c.NextState[0] - c.State[0] })
	goal := Func(func(c Context) float64 {
		if c.Done {
			return 1
		}
		return 0
	})
	s, err := NewSum(
		Term{Name: "progress", Weight: 0.5, Reward: progress},
		Term{Name: "goal", Weight: 10, Reward: goal},
		Term{Name: "idle", Weight: 0, Reward: Func(func(Context) float64 { return 100 })},
	)
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"progress", "goal", "idle"}; !equalStrings(s.Names(), want) {
		t.Fatalf("Names = %v", s.Names())
	}

	c := Context{State: []float64{1}, NextState: []float64{3}, Done: true}
	total, parts := s.Breakdown(c)
	if parts["progress"] != 1 || parts["goal"] != 10 || parts["idle"] != 0 {
		t.Fatalf("parts = %v", parts)
	}
	if total != 11 || s.Score(c) != total {
		t.Fatalf("total = %v, Score = %v; want 11", total, s.Score(c))
	}
}

func TestSumKeepsItsTermsSafe(t *testing.T) {
	terms := []Term{{Name: "a", Weight: 1, Reward: Func(func(Context) float64 { return 1 })}}
	s, err := NewSum(terms...)
	if err != nil {
		t.Fatal(err)
	}
	terms[0].Weight = 99 // changing the caller's slice must not change the sum
	if got := s.Score(Context{}); got != 1 {
		t.Fatalf("Score = %v, want 1", got)
	}
}

func TestLimitPenalizesOnlyAboveBudget(t *testing.T) {
	cost := func(c Context) float64 { return c.Action[0] }
	r, err := NewLimit(cost, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	cases := map[float64]float64{0: 0, 2: 0, 3: -3, 5: -9}
	for a, want := range cases {
		if got := r.Score(Context{Action: []float64{a}}); got != want {
			t.Errorf("cost %v: reward %v, want %v", a, got, want)
		}
	}
	for _, args := range []struct {
		fn          func(Context) float64
		budget, pen float64
		name        string
	}{
		{nil, 0, 1, "nil cost"},
		{cost, math.Inf(1), 1, "infinite budget"},
		{cost, 0, -1, "negative penalty"},
		{cost, 0, math.NaN(), "NaN penalty"},
	} {
		if _, err := NewLimit(args.fn, args.budget, args.pen); err == nil {
			t.Errorf("%s: no error", args.name)
		}
	}
}

func TestForbid(t *testing.T) {
	r, err := NewForbid(func(c Context) bool { return c.Action[0] == 1 }, 4)
	if err != nil {
		t.Fatal(err)
	}
	if r.Score(Context{Action: []float64{1}}) != -4 || r.Score(Context{Action: []float64{0}}) != 0 {
		t.Fatal("Forbid gave the wrong reward")
	}
	if _, err := NewForbid(nil, 1); err == nil {
		t.Error("nil predicate accepted")
	}
	if _, err := NewForbid(func(Context) bool { return true }, -1); err == nil {
		t.Error("negative penalty accepted")
	}
}

func TestClip(t *testing.T) {
	base := Func(func(c Context) float64 { return c.State[0] })
	r, err := NewClip(base, -1, 1)
	if err != nil {
		t.Fatal(err)
	}
	for in, want := range map[float64]float64{-5: -1, -1: -1, 0.25: 0.25, 1: 1, 7: 1} {
		if got := r.Score(Context{State: []float64{in}}); got != want {
			t.Errorf("clip(%v) = %v, want %v", in, got, want)
		}
	}
	open, err := NewClip(base, math.Inf(-1), math.Inf(1))
	if err != nil {
		t.Fatal(err)
	}
	if open.Score(Context{State: []float64{1e300}}) != 1e300 {
		t.Error("infinite bounds should not clip")
	}
	if _, err := NewClip(base, 2, 1); err == nil {
		t.Error("lo above hi accepted")
	}
	if _, err := NewClip(base, math.NaN(), 1); err == nil {
		t.Error("NaN bound accepted")
	}
	if _, err := NewClip(nil, 0, 1); err == nil {
		t.Error("nil reward accepted")
	}
}

func TestNormalizerStatistics(t *testing.T) {
	values := []float64{1, 2, 3, 4, 5}
	var i int
	base := Func(func(Context) float64 { v := values[i]; i++; return v })
	n, err := NewNormalizer(base, 1e-12)
	if err != nil {
		t.Fatal(err)
	}
	var last float64
	for range values {
		last = n.Score(Context{})
	}
	count, mean, std := n.Stats()
	if count != 5 || math.Abs(mean-3) > 1e-12 {
		t.Fatalf("count %d, mean %v; want 5, 3", count, mean)
	}
	if want := math.Sqrt(2); math.Abs(std-want) > 1e-12 {
		t.Fatalf("std = %v, want %v", std, want)
	}
	// After the last update the reward 5 is (5-3)/sqrt(2).
	if want := 2 / math.Sqrt(2); math.Abs(last-want) > 1e-9 {
		t.Fatalf("normalized reward = %v, want %v", last, want)
	}
}

func TestNormalizerIgnoresNonFinite(t *testing.T) {
	values := []float64{math.NaN(), math.Inf(1), 4}
	var i int
	base := Func(func(Context) float64 { v := values[i]; i++; return v })
	n, _ := NewNormalizer(base, 1)
	first, second := n.Score(Context{}), n.Score(Context{})
	if first != 0 || second != 0 {
		t.Fatal("non-finite rewards should be returned as zero")
	}
	if count, _, _ := n.Stats(); count != 0 {
		t.Fatalf("non-finite rewards were counted: %d", count)
	}
	n.Score(Context{}) // first finite reward: no spread yet
	if _, _, std := n.Stats(); std != 0 {
		t.Fatalf("std of one reward = %v, want 0", std)
	}
}

func TestNormalizerValidation(t *testing.T) {
	base := Func(func(Context) float64 { return 0 })
	if _, err := NewNormalizer(base, 0); err == nil {
		t.Error("zero eps accepted")
	}
	if _, err := NewNormalizer(nil, 1); err == nil {
		t.Error("nil reward accepted")
	}
}

func TestShaping(t *testing.T) {
	base := Func(func(c Context) float64 { return 1 })
	phi := func(s []float64) float64 { return s[0] }
	r, err := NewShaping(base, phi, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// 1 + 0.5 * phi(next) - phi(state)
	got := r.Score(Context{State: []float64{2}, NextState: []float64{4}})
	if got != 1+0.5*4-2 {
		t.Fatalf("shaped reward = %v, want %v", got, 1+0.5*4-2)
	}
	// The potential after a terminal step is zero.
	got = r.Score(Context{State: []float64{2}, NextState: []float64{4}, Done: true})
	if got != 1-2 {
		t.Fatalf("terminal shaped reward = %v, want %v", got, 1-2)
	}

	if _, err := NewShaping(base, nil, 0.9); err == nil {
		t.Error("nil potential accepted")
	}
	if _, err := NewShaping(base, phi, 1.5); err == nil {
		t.Error("gamma above 1 accepted")
	}
	if _, err := NewShaping(nil, phi, 0.9); err == nil {
		t.Error("nil reward accepted")
	}
}

func equalStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
