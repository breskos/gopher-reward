package envs

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward"
)

func newRand(seed uint64) *rand.Rand {
	return rand.New(rand.NewPCG(seed, 1))
}

func TestConstructorsRejectInvalidArguments(t *testing.T) {
	bad := map[string]func() error{
		"bandit empty":           func() error { _, err := NewBandit(nil, nil); return err },
		"bandit above one":       func() error { _, err := NewBandit([]float64{1.2}, nil); return err },
		"drift arm count":        func() error { _, err := NewDriftingBandit([]float64{.5}, []float64{.5, .5}, 0, nil); return err },
		"drift bad before":       func() error { _, err := NewDriftingBandit([]float64{-1}, []float64{.5}, 0, nil); return err },
		"drift bad after":        func() error { _, err := NewDriftingBandit([]float64{.5}, []float64{math.NaN()}, 0, nil); return err },
		"contextual no features": func() error { _, err := NewContextualBandit([][]float64{{}}, 0, nil); return err },
		"contextual ragged":      func() error { _, err := NewContextualBandit([][]float64{{1}, {1, 2}}, 0, nil); return err },
		"contextual inf noise":   func() error { _, err := NewContextualBandit([][]float64{{1}}, math.Inf(1), nil); return err },
		"chain zero states":      func() error { _, err := NewChain(0, nil); return err },
		"chain negative states":  func() error { _, err := NewChain(-3, nil); return err },
	}
	for name, f := range bad {
		if err := f(); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestConstructorsAcceptBoundaryValues(t *testing.T) {
	if _, err := NewBandit([]float64{0, 1}, nil); err != nil {
		t.Errorf("probabilities 0 and 1 rejected: %v", err)
	}
	if _, err := NewContextualBandit([][]float64{{0}}, 0, nil); err != nil {
		t.Errorf("zero weight and zero noise rejected: %v", err)
	}
	if _, err := NewChain(2, nil); err != nil {
		t.Errorf("two-state chain rejected: %v", err)
	}
	if _, err := NewDriftingBandit([]float64{.5}, []float64{.5}, 0, nil); err != nil {
		t.Errorf("change at step 0 rejected: %v", err)
	}
}

func TestCartPoleSpacesAndDefaultReward(t *testing.T) {
	e, err := NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if e.ObservationSpace().Dim() != 4 || e.ActionSpace().Width() != 2 {
		t.Fatalf("spaces: obs %d, act %d", e.ObservationSpace().Dim(), e.ActionSpace().Width())
	}
	_, _ = e.Reset(newRand(1))
	st, err := e.Step([]float64{0})
	if err != nil || st.Reward != 1 {
		t.Fatalf("default reward = %v, %v; want 1", st.Reward, err)
	}
}

func TestChainDefaultRewardDelayedOnlyAtGoal(t *testing.T) {
	c, _ := NewChain(2, nil)
	steps := trace(t, c, 1, []float64{1})
	if steps[1].Reward != 1 {
		t.Fatalf("goal step reward = %v, want 1", steps[1].Reward)
	}
}

func TestBanditProbabilitiesAreCopiedAtConstruction(t *testing.T) {
	p := []float64{0.1, 0.9}
	b, err := NewBandit(p, nil)
	if err != nil {
		t.Fatal(err)
	}
	p[1] = 0
	if b.BestArm() != 1 {
		t.Fatal("constructor kept the caller's slice")
	}
}

func TestContextualWeightsAreCopiedAtConstruction(t *testing.T) {
	w := [][]float64{{1, 0}, {0, 1}}
	c, err := NewContextualBandit(w, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	w[0][0] = -100
	k, err := c.BestAction([]float64{1, 0})
	if err != nil || k != 0 {
		t.Fatalf("BestAction = %d, %v; the caller changed the weights", k, err)
	}
}

func TestCustomRewardOnEveryEnvironment(t *testing.T) {
	always := constReward(5)
	b, _ := NewBandit([]float64{1}, always)
	c, _ := NewContextualBandit([][]float64{{1}}, 0, always)
	ch, _ := NewChain(3, always)
	cp, _ := NewCartPole(always)
	for _, step := range []func() float64{
		func() float64 { _, _ = b.Reset(newRand(1)); st, _ := b.Step([]float64{0}); return st.Reward },
		func() float64 { _, _ = c.Reset(newRand(1)); st, _ := c.Step([]float64{0}); return st.Reward },
		func() float64 { _, _ = ch.Reset(newRand(1)); st, _ := ch.Step([]float64{1}); return st.Reward },
		func() float64 { _, _ = cp.Reset(newRand(1)); st, _ := cp.Step([]float64{1}); return st.Reward },
	} {
		if got := step(); got != 5 {
			t.Fatalf("custom reward not used: %v", got)
		}
	}
}

func constReward(v float64) reward.Reward {
	return reward.Func(func(reward.Context) float64 { return v })
}
