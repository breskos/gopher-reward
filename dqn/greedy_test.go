package dqn

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
)

// TestGreedyPlaysTheArgmax checks Greedy on a network with a known output: the
// action of the largest output, and a fixed 0 when the input has the wrong size.
func TestGreedyPlaysTheArgmax(t *testing.T) {
	q, err := nn.New(nn.Config{Inputs: 2, Hidden: []int{4}, Outputs: 3,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	obs := []float64{0.3, -0.7}
	qs, err := q.Predict(obs)
	if err != nil {
		t.Fatal(err)
	}
	want := argmax(qs)
	if got := Greedy(q)(obs)[0]; got != float64(want) {
		t.Errorf("Greedy = %v, want the argmax %d of %v", got, want, qs)
	}
	if got := Greedy(q)([]float64{1, 2, 3})[0]; got != 0 {
		t.Errorf("Greedy on a wrong-size input = %v, want 0", got)
	}
}

// TestCheckScoreUsesTheActionMask trains with an action mask and KeepBest, so
// that the checks score the greedy policy under the mask.
func TestCheckScoreUsesTheActionMask(t *testing.T) {
	cfg := smallDQN(14)
	cfg.KeepBest, cfg.CheckEvery, cfg.CheckEpisodes = true, 200, 2
	cfg.CheckEnv = func() env.Env { return mustCart(t) }
	cfg.ActionMask = func([]float64) []bool { return []bool{true, true} }
	res, err := Train(context.Background(), mustCart(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.BestStep == 0 {
		t.Error("KeepBest with a mask kept no best network")
	}
}
