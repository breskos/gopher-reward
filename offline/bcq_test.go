package offline

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// The BCQ gate on random cart-pole play: its policy must beat the random level that
// behaviour cloning copies (about 21). The exploratory run reached about 296.
func TestBCQBeatsBehaviourCloningOnRandomPlay(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several networks")
	}
	ctx := context.Background()
	data := randomCartPoleLog(t, 200, 1)
	res, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: BCQ, TotalSteps: 40000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	got := evalPolicy(t, res.Policy(), 50, 1001)
	t.Logf("bcq: %.1f", got)
	if got < 100 {
		t.Fatalf("bcq reaches %.1f from random play, want at least 100", got)
	}
}

// evalPolicy returns the mean return of pol over episodes of cart-pole.
func evalPolicy(t *testing.T, pol func([]float64) []float64, episodes int, seed uint64) float64 {
	t.Helper()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), e, pol, eval.Config{Episodes: episodes, Seed: seed})
	if err != nil {
		t.Fatal(err)
	}
	return sum.MeanReturn
}

func TestProbsNeedsDiscreteActions(t *testing.T) {
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data := []transition.Transition{{State: []float64{0}, Action: []float64{0.5}, NextState: []float64{0}, Probability: 1}}
	bc, err := BehaviourCloning(context.Background(), data, box, BCConfig{TotalSteps: 10, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := bc.Probs([]float64{0}); err == nil {
		t.Fatal("Probs on a box accepted")
	}
}

func TestDiscreteConfigRejectsBadValues(t *testing.T) {
	bad := []DiscreteConfig{
		{Gamma: 1.5},
		{LearningRate: -1},
		{Expectile: 0.2},
		{BCQThreshold: 2},
		{CQLAlpha: -1},
	}
	for i, cfg := range bad {
		if _, err := cfg.withDefaults(); err == nil {
			t.Errorf("config %d accepted: %+v", i, cfg)
		}
	}
}
