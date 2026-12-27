package pg

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/rollout"
)

var testBlockMask = []bool{true, false, true, false, true, true, true, false, true}

// With a mask the gradient of a multi-discrete step is still the derivative of
// its loss, and the forbidden choices get none.
func TestMaskedMultiGradientMatchesFiniteDifferences(t *testing.T) {
	z := []float64{0.3, -0.2, 0.9, 0.1, -0.4, 0.5, -1.1, 0.2, 0.7}
	a := []float64{2, 1, 3}
	p := maskBlocks(blockSoftmax(z, testBlocks, nil), testBlocks, testBlockMask)
	lp := multiLogp(p, testBlocks, a)
	for _, m := range []Method{A2C, PPO, TRPO} {
		h := &polHead{steps: []rollout.Step{{Vector: a, LogProb: lp + 0.05}}, adv: []float64{0.9}, method: m, eps: 0.2,
			blocks: testBlocks, masks: [][]bool{testBlockMask}}
		got := make([]float64, len(z))
		h.multiGrad(0, z, got, 0.02)
		const step = 1e-6
		for i := range z {
			up := append([]float64(nil), z...)
			down := append([]float64(nil), z...)
			up[i] += step
			down[i] -= step
			want := (multiLossAt(h, up, 0.02) - multiLossAt(h, down, 0.02)) / (2 * step)
			if math.Abs(got[i]-want) > 1e-6*math.Max(1, math.Abs(want)) {
				t.Fatalf("%v: dz[%d] = %v, numeric %v", m, i, got[i], want)
			}
			if !testBlockMask[i] && got[i] != 0 {
				t.Fatalf("%v: forbidden choice %d has gradient %v", m, i, got[i])
			}
		}
		// The KL divergence of TRPO is over the restricted blocks, so a change of
		// a forbidden logit changes nothing.
		moved := append([]float64(nil), z...)
		moved[1] += 3
		if kl := h.klAt(0, z, moved, nil); math.Abs(kl) > 1e-15 {
			t.Fatalf("%v: KL %v after moving a forbidden logit", m, kl)
		}
		if e := h.entropy(0, z); !(e > 0) || math.IsInf(e, 0) {
			t.Fatalf("%v: entropy %v", m, e)
		}
	}
}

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

// A masked multi-discrete run never takes a forbidden choice, learns the dials,
// and its Policy keeps to the mask.
func TestMaskedMultiDiscreteLearnsTheDials(t *testing.T) {
	for _, m := range []Method{PPO, A2C, TRPO} {
		t.Run(m.String(), func(t *testing.T) {
			forbidden := 0
			cfg := Config{Method: m, TotalSteps: 8000, Rollout: 200, Hidden: []int{32}, Epochs: 4, MiniBatch: 50, LearningRate: 3e-3, Seed: 1}
			cfg.ActionMask = dialsMask
			e := &maskWatch{Env: newTestDials(t), mask: dialsMask, forbidden: &forbidden}
			res, err := Train(context.Background(), e, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if forbidden != 0 {
				t.Fatalf("%v: %d forbidden choices taken", m, forbidden)
			}
			score, err := eval.Run(context.Background(), newTestDials(t), res.Policy(), eval.Config{Episodes: 20, Seed: 5})
			if err != nil {
				t.Fatal(err)
			}
			if score.MeanReturn < 9 {
				t.Errorf("%v: greedy return %.2f, want at least 9 of 10", m, score.MeanReturn)
			}
		})
	}
}

// maskWatch counts the actions that its mask forbids.
type maskWatch struct {
	env.Env
	mask      func([]float64) []bool
	obs       []float64
	forbidden *int
}

func (w *maskWatch) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := w.Env.Reset(rng)
	w.obs = obs
	return obs, err
}

func (w *maskWatch) Step(a []float64) (env.Step, error) {
	m := w.mask(w.obs)
	if !m[int(a[0])] || !m[3+int(a[1])] {
		*w.forbidden++
	}
	st, err := w.Env.Step(a)
	w.obs = st.Observation
	return st, err
}

// MaskedMultiGreedy plays the best allowed choice of every dimension, even
// when a forbidden one has the highest logit, and the first choices when the
// mask does not fit.
func TestMaskedMultiGreedy(t *testing.T) {
	actor, err := nn.New(nn.Config{Inputs: 1, Hidden: nil, Outputs: 5, OutputActivation: nn.Linear})
	if err != nil {
		t.Fatal(err)
	}
	l := actor.Layers[0]
	for i := range l.Weights {
		l.Weights[i] = 0
	}
	copy(l.Biases, []float64{3, 2, 1, 5, 4}) // dimension 0 prefers 0, dimension 1 prefers 0 of 2
	sizes := []int{3, 2}
	got := MaskedMultiGreedy(actor, sizes, func([]float64) []bool { return []bool{false, true, true, false, true} })([]float64{0})
	if got[0] != 1 || got[1] != 1 {
		t.Fatalf("masked greedy %v, want [1 1]", got)
	}
	for name, m := range map[string][]bool{
		"short":     {true},
		"no choice": {true, true, true, false, false},
	} {
		got := MaskedMultiGreedy(actor, sizes, func([]float64) []bool { return m })([]float64{0})
		if got[0] != 0 || got[1] != 0 {
			t.Errorf("%s: %v, want the first choices", name, got)
		}
	}
	if got := MaskedMultiGreedy(actor, sizes, func([]float64) []bool { return []bool{true, true, true, true, true} })([]float64{0, 1}); got[0] != 0 || got[1] != 0 {
		t.Errorf("an observation of the wrong size: %v", got)
	}
	if got := MaskedMultiGreedy(actor, []int{2, 2}, func([]float64) []bool { return []bool{true, true, true, true} })([]float64{0}); got[0] != 0 || got[1] != 0 {
		t.Errorf("sizes that do not fit the actor: %v", got)
	}
}
