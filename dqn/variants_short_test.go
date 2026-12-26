package dqn

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// TestRainbowShortRun trains the Rainbow configuration for a few hundred steps
// in short mode: the soft target update of the noisy, dueling, quantile network
// runs, and two runs with one seed agree. Learning is checked by the Rainbow gate.
func TestRainbowShortRun(t *testing.T) {
	cfg := Rainbow()
	if !cfg.Double || !cfg.Dueling || !cfg.Noisy || !cfg.Prioritized || cfg.NSteps != 3 || cfg.Quantiles != 51 || cfg.TargetTau != 0.01 {
		t.Fatalf("Rainbow() is %+v", cfg)
	}
	cfg.TotalSteps, cfg.Warmup, cfg.BatchSize, cfg.Hidden, cfg.Seed = 600, 100, 16, []int{16}, 2
	cfg.MaxGradNorm = 0.01 // small, so that the gradient clipping acts
	var returns [2][]float64
	for i := range returns {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if res.Updates == 0 {
			t.Fatal("no updates")
		}
		returns[i] = res.Returns
	}
	if len(returns[0]) != len(returns[1]) {
		t.Fatalf("%d and %d episodes with one seed", len(returns[0]), len(returns[1]))
	}
	for i := range returns[0] {
		if returns[0][i] != returns[1][i] {
			t.Fatalf("episode %d: %v and %v with one seed", i, returns[0][i], returns[1][i])
		}
	}
}

func TestClipNormScalesTheJointNorm(t *testing.T) {
	a, b := []float64{3, 0}, []float64{0, 4}
	clipNorm(1, a, b)
	norm := math.Sqrt(a[0]*a[0] + b[1]*b[1])
	if math.Abs(norm-1) > 1e-12 || math.Abs(a[0]/b[1]-0.75) > 1e-12 {
		t.Fatalf("clipped to %v and %v, want the joint norm 1 with the direction kept", a, b)
	}
	c := []float64{0.3}
	clipNorm(1, c)
	clipNorm(0, c)
	if c[0] != 0.3 {
		t.Fatalf("a gradient inside the limit or with the limit off changed to %v", c[0])
	}
}

func TestLearnersRefuseToBlendWithOtherKinds(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	plain, err := newLearner(Config{Hidden: []int{4}}, 2, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	net, err := newLearner(Config{Hidden: []int{4}, Dueling: true}, 2, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	if err := plain.blend(net, 0.5); err == nil {
		t.Error("a plain learner blended with a dueling one")
	}
	if err := net.blend(plain, 0.5); err == nil {
		t.Error("a dueling learner blended with a plain one")
	}
	if a, err := plain.noisyAct([]float64{0, 0}, nil, nil); err != nil || a < 0 || a > 1 {
		t.Errorf("noisyAct of a plain learner: %d, %v", a, err)
	}
}
