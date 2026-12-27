package bandit

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

func TestSharedLinUCBChecks(t *testing.T) {
	if _, err := NewSharedLinUCB(SharedConfig{}); err == nil {
		t.Error("zero features were accepted")
	}
	if _, err := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: -1}); err == nil {
		t.Error("a negative alpha was accepted")
	}
	if _, err := NewSharedLinUCB(SharedConfig{Dim: 2, Lambda: -1}); err == nil {
		t.Error("a negative lambda was accepted")
	}
	s, err := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: 1})
	if err != nil {
		t.Fatal(err)
	}
	for name, fs := range map[string][][]float64{
		"none":       nil,
		"short":      {{1}},
		"not finite": {{1, math.NaN()}},
	} {
		if _, err := s.Act(fs); err == nil {
			t.Errorf("%s: Act accepted", name)
		}
		if _, err := s.Probabilities(fs); err == nil {
			t.Errorf("%s: Probabilities accepted", name)
		}
	}
	if err := s.Update([]float64{1, 2}, math.Inf(1)); err == nil {
		t.Error("an infinite reward was accepted")
	}
	if err := s.Update([]float64{1}, 1); err == nil {
		t.Error("a short feature vector was accepted")
	}
}

// The shared model learns a linear reward from one action and transfers it to
// the others: after rewards for two candidates it ranks a third it never saw.
func TestSharedLinUCBTransfers(t *testing.T) {
	s, err := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: 0})
	if err != nil {
		t.Fatal(err)
	}
	for range 50 {
		mustUpdate(t, s.Update([]float64{1, 1}, 1))
		mustUpdate(t, s.Update([]float64{1, 2}, 2))
	}
	fs := [][]float64{{1, 1}, {1, 3}, {1, 2}}
	c, err := s.Act(fs)
	if err != nil {
		t.Fatal(err)
	}
	if c.Action != 1 || c.Probability != 1 {
		t.Fatalf("choice %+v, want the unseen candidate with the larger feature", c)
	}
	p, _ := s.Probabilities(fs)
	if p[1] != 1 || p[0] != 0 {
		t.Fatalf("probabilities %v", p)
	}
	e, _ := s.Estimate(fs)
	if math.Abs(e[1]-3) > 0.1 || s.Count() != 100 || len(s.Coefficients()) != 2 {
		t.Fatalf("estimate %v, count %d", e, s.Count())
	}
}

func TestSharedModelLearnsThePrice(t *testing.T) {
	r, err := sharedRounds(7, 5000, 2)
	if err != nil {
		t.Fatal(err)
	}
	if r > 2000 {
		t.Fatalf("the shared model needed %d rounds to reach 99 %%", r)
	}
}

func TestNeuralLinearChecks(t *testing.T) {
	for name, bad := range map[string]NeuralConfig{
		"dim":    {},
		"hidden": {Dim: 2, Hidden: []int{}},
		"every":  {Dim: 2, TrainEvery: -1},
		"rate":   {Dim: 2, LearningRate: -1},
		"alpha":  {Dim: 2, Alpha: -1},
		"layer":  {Dim: 2, Hidden: []int{0}},
	} {
		if _, err := NewNeuralLinear(bad); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	n, err := NewNeuralLinear(NeuralConfig{Dim: 2, TrainEvery: 5, MaxData: 8, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n.Act(nil); err == nil {
		t.Error("no candidates were accepted")
	}
	if _, err := n.Probabilities([][]float64{{1}}); err == nil {
		t.Error("a short vector was accepted")
	}
	if err := n.Update([]float64{1}, 1); err == nil {
		t.Error("a short vector was accepted by Update")
	}
	if err := n.Update([]float64{1, 1}, math.NaN()); err == nil {
		t.Error("a reward that is not a number was accepted")
	}
	for i := range 12 {
		if err := n.Update([]float64{float64(i), 1}, float64(i)); err != nil {
			t.Fatal(err)
		}
	}
	if n.Trainings() != 2 || len(n.xs) != 8 {
		t.Fatalf("%d trainings, %d rewards kept", n.Trainings(), len(n.xs))
	}
	p, err := n.Probabilities([][]float64{{0, 1}, {11, 1}})
	if err != nil || p[0]+p[1] != 1 {
		t.Fatalf("probabilities %v, %v", p, err)
	}
	if _, err := n.Estimate([][]float64{{0, 1}}); err != nil {
		t.Fatal(err)
	}
}

func TestNeuralLinearLearnsTheBump(t *testing.T) {
	n, err := NewNeuralLinear(NeuralConfig{Dim: 3, Alpha: 0.1, Seed: 4})
	if err != nil {
		t.Fatal(err)
	}
	r, err := playBump(n, 4, 1500, 300)
	if err != nil {
		t.Fatal(err)
	}
	if r < 0.9 {
		t.Fatalf("neural model at %.3f of the oracle", r)
	}
}

func TestFlattenAndUnflatten(t *testing.T) {
	fs := [][]float64{{1, 2}, {3, 4}, {5, 6}}
	x := Flatten(fs)
	back, err := Unflatten(x, 2)
	if err != nil || len(back) != 3 || back[2][1] != 6 {
		t.Fatalf("%v, %v", back, err)
	}
	for _, d := range []int{0, 4} {
		if _, err := Unflatten(x, d); err == nil {
			t.Errorf("dim %d accepted", d)
		}
	}
}

// A log of flattened decisions made by a uniform policy evaluates the shared
// model off-policy: the doubly robust estimate covers its true value.
func TestFeatureLearnersWithTheEstimators(t *testing.T) {
	s, err := NewSharedLinUCB(SharedConfig{Dim: 4})
	if err != nil {
		t.Fatal(err)
	}
	task := featurePricing{rng: rand.New(rand.NewPCG(5, 6))}
	for range 2000 {
		sg := task.segment()
		fs := task.features(sg)
		a := task.rng.IntN(len(fs))
		mustUpdate(t, s.Update(fs[a], task.revenue(pricingPrices[a], sg)+0.5*task.rng.NormFloat64()))
	}
	var data []transition.Transition
	truth := 0.0
	const n = 3000
	for range n {
		sg := task.segment()
		fs := task.features(sg)
		c, _ := s.Act(fs)
		truth += task.revenue(pricingPrices[c.Action], sg) / n
		a := task.rng.IntN(len(fs))
		data = append(data, transition.Transition{
			State: Flatten(fs), Action: []float64{float64(a)}, Probability: 1 / float64(len(fs)),
			Reward: task.revenue(pricingPrices[a], sg) + 0.5*task.rng.NormFloat64(), Done: true,
		})
	}
	est, err := ope.DR(data, FeaturePolicy(s, 4), SharedRewardModel(s, 4), ope.Options{Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if !est.Contains(truth) && math.Abs(est.Value-truth) > 0.05 {
		t.Fatalf("doubly robust %v, truth %v", est, truth)
	}
	if p := FeaturePolicy(s, 4)([]float64{1, 2, 3}); p != nil {
		t.Errorf("a context that does not split gave %v", p)
	}
	if p := FeaturePolicy(s, 3)([]float64{1, 2, 3}); p != nil {
		t.Errorf("a context the learner rejects gave %v", p)
	}
	m := SharedRewardModel(s, 4)
	if !math.IsNaN(m([]float64{1, 2, 3}, 0)) || !math.IsNaN(m(Flatten(task.features(0)), 99)) {
		t.Error("a bad context or action gave a reward")
	}
	if !math.IsNaN(SharedRewardModel(s, 2)([]float64{1, 2}, 0)) {
		t.Error("a vector the learner rejects gave a reward")
	}
}

func mustUpdate(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
