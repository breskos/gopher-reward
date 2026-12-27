package dqn

import (
	"context"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
)

// dialsMask forbids, for every observation of the dials, one wrong setting of
// each dial, so the target stays allowed.
func dialsMask(obs []float64) []bool {
	m := []bool{true, true, true, true, true, true}
	for d := range 2 {
		for s := range 3 {
			if obs[3*d+s] == 1 {
				m[3*d+(s+1+d)%3] = false
			}
		}
	}
	return m
}

// maskWatch counts the actions its mask forbids.
type maskWatch struct {
	env.Env
	mask      func([]float64) []bool
	obs       []float64
	forbidden int
}

func (w *maskWatch) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := w.Env.Reset(rng)
	w.obs = obs
	return obs, err
}

func (w *maskWatch) Step(a []float64) (env.Step, error) {
	m := w.mask(w.obs)
	if !m[int(a[0])] || !m[3+int(a[1])] {
		w.forbidden++
	}
	st, err := w.Env.Step(a)
	w.obs = st.Observation
	return st, err
}

// Masked branching DQN never takes a forbidden choice, in exploration or
// greedily, learns the dials, and its Policy keeps to the mask.
func TestMaskedBranchingLearnsTheDials(t *testing.T) {
	cfg := smallBranch(1)
	cfg.ActionMask = dialsMask
	w := &maskWatch{Env: dials(t), mask: dialsMask}
	res, err := TrainBranching(context.Background(), w, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if w.forbidden != 0 {
		t.Fatalf("%d forbidden choices taken", w.forbidden)
	}
	score, err := eval.Run(context.Background(), dials(t), res.Policy(), eval.Config{Episodes: 20, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	if score.MeanReturn < 9 {
		t.Errorf("greedy return %.2f, want at least 9 of 10", score.MeanReturn)
	}
}

func TestMaskedBranchingRefusesBadMasks(t *testing.T) {
	for name, m := range map[string][]bool{
		"short":     {true, true},
		"no choice": {true, true, true, false, false, false},
	} {
		cfg := smallBranch(1)
		cfg.ActionMask = func([]float64) []bool { return m }
		if _, err := TrainBranching(context.Background(), dials(t), cfg); err == nil || !strings.Contains(err.Error(), "ActionMask") {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A mask that turns bad only on later states fails in the update, where the
	// next state's mask is checked.
	calls := 0
	cfg := smallBranch(1)
	cfg.EpsilonStart, cfg.EpsilonEnd = 1, 1
	cfg.ActionMask = func([]float64) []bool {
		calls++
		if calls > cfg.Warmup+5 {
			return []bool{true}
		}
		return []bool{true, true, true, true, true, true}
	}
	if _, err := TrainBranching(context.Background(), dials(t), cfg); err == nil {
		t.Error("a mask of the wrong length was accepted")
	}
}

// MaskedBranchGreedy plays the best allowed choice of every dimension, and the
// first choices when the mask or the observation does not fit.
func TestMaskedBranchGreedy(t *testing.T) {
	q, err := nn.New(nn.Config{Inputs: 1, Outputs: 5, OutputActivation: nn.Linear})
	if err != nil {
		t.Fatal(err)
	}
	l := q.Layers[0]
	for i := range l.Weights {
		l.Weights[i] = 0
	}
	copy(l.Biases, []float64{3, 2, 1, 5, 4})
	sizes := []int{3, 2}
	if got := MaskedBranchGreedy(q, sizes, func([]float64) []bool { return []bool{false, true, true, false, true} })([]float64{0}); got[0] != 1 || got[1] != 1 {
		t.Fatalf("masked greedy %v, want [1 1]", got)
	}
	for name, c := range map[string]struct {
		sizes []int
		m     []bool
		obs   []float64
	}{
		"short mask":      {sizes, []bool{true}, []float64{0}},
		"wrong obs":       {sizes, []bool{true, true, true, true, true}, []float64{0, 1}},
		"sizes too small": {[]int{2, 2}, []bool{true, true, true, true}, []float64{0}},
	} {
		got := MaskedBranchGreedy(q, c.sizes, func([]float64) []bool { return c.m })(c.obs)
		for _, v := range got {
			if v != 0 {
				t.Errorf("%s: %v, want the first choices", name, got)
			}
		}
	}
}
