package dqn

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/transition"
)

func learnTestParams(t *testing.T, withMask bool) learnParams {
	t.Helper()
	lp := learnParams{
		gamma: 0.9, rng: rand.New(rand.NewPCG(1, 2)), huber: 1,
		step: nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 1e-3, Rand: rand.New(rand.NewPCG(3, 4))},
	}
	if withMask {
		lp.mask = func(obs []float64) []bool { return []bool{true, true} }
	}
	return lp
}

// goodBatch returns transitions for a learner with four inputs and two actions.
func goodBatch(n int) []transition.Transition {
	out := make([]transition.Transition, n)
	for i := range out {
		out[i] = transition.Transition{
			State: []float64{0.1, 0.2, 0.3, 0.4}, Action: []float64{float64(i % 2)}, Reward: 1,
			NextState: []float64{0.2, 0.1, 0.0, 0.5}, Probability: 1,
		}
	}
	return out
}

func weightsOf(n int) []float64 {
	w := make([]float64, n)
	for i := range w {
		w[i] = 1
	}
	return w
}

func TestPlainLearnerReportsBadInputs(t *testing.T) {
	cfg := Config{Hidden: []int{8}, Seed: 1}
	l, err := newLearner(cfg, 4, 2, rand.New(rand.NewPCG(9, 9)))
	if err != nil {
		t.Fatal(err)
	}
	p := l.(*plainLearner)
	other, err := newNetLearner(Config{Hidden: []int{8}, Dueling: true}, 4, 2, rand.New(rand.NewPCG(9, 9)))
	if err != nil {
		t.Fatal(err)
	}

	if _, err := p.greedy([]float64{1, 2}, nil); err == nil {
		t.Error("greedy accepted an observation of the wrong size")
	}
	if err := p.blend(other, 0.5); err == nil {
		t.Error("blend with another kind of learner accepted")
	}
	if _, err := p.learn(goodBatch(4), weightsOf(4), other, learnTestParams(t, false)); err == nil {
		t.Error("target of another kind of learner accepted")
	}

	bad := goodBatch(4)
	bad[1].NextState = []float64{1, 2} // wrong size for the target network
	for _, lp := range []learnParams{learnTestParams(t, false), func() learnParams { p := learnTestParams(t, true); p.double = true; return p }()} {
		if _, err := p.learn(bad, weightsOf(4), p, lp); err == nil {
			t.Error("next state of the wrong size accepted")
		}
	}

	mixed := goodBatch(4)
	mixed[2].State = []float64{1, 2} // rows of different sizes in the batch
	if _, err := p.learn(mixed, weightsOf(4), p, learnTestParams(t, true)); err == nil {
		t.Error("batch with rows of different sizes accepted")
	}
}

func TestNetLearnerReportsBadInputs(t *testing.T) {
	for _, variant := range []Config{
		{Hidden: []int{8}, Dueling: true},
		{Hidden: []int{8}, Quantiles: 3},
		{Hidden: []int{8}, Noisy: true},
	} {
		n, err := newNetLearner(variant, 4, 2, rand.New(rand.NewPCG(9, 9)))
		if err != nil {
			t.Fatal(err)
		}
		if _, err := n.greedy([]float64{1}, nil); err == nil {
			t.Errorf("%+v: greedy accepted a short observation", variant)
		}
		if _, err := n.noisyAct([]float64{1}, nil, rand.New(rand.NewPCG(1, 1))); err == nil {
			t.Errorf("%+v: noisy action accepted a short observation", variant)
		}
		if err := n.blend(&plainLearner{}, 0.5); err == nil {
			t.Errorf("%+v: blend with a plain learner accepted", variant)
		}
		bad := goodBatch(4)
		bad[0].NextState = []float64{1}
		if _, err := n.learn(bad, weightsOf(4), n, learnTestParams(t, true)); err == nil {
			t.Errorf("%+v: next state of the wrong size accepted", variant)
		}
		mixed := goodBatch(4)
		mixed[1].State = []float64{1}
		if _, err := n.learn(mixed, weightsOf(4), n, learnTestParams(t, false)); err == nil {
			t.Errorf("%+v: batch with rows of different sizes accepted", variant)
		}
	}
}
