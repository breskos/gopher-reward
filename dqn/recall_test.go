package dqn

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// recall is a two-step task that needs memory. A hidden bit is shown at the
// start only, as −1 or +1. The second step pays 1 when the action matches the
// bit and 0 otherwise. A policy that sees only the current observation is at
// chance; one that sees the last two observations can do better.
type recall struct {
	bit  float64
	step int
}

func (r *recall) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{-1}, []float64{1})
	return b
}

func (r *recall) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(2)
	return d
}

func (r *recall) Reset(rng *rand.Rand) ([]float64, error) {
	r.step = 0
	r.bit = 1
	if rng.IntN(2) == 0 {
		r.bit = -1
	}
	return []float64{r.bit}, nil
}

func (r *recall) Step(action []float64) (env.Step, error) {
	r.step++
	if r.step == 1 {
		return env.Step{Observation: []float64{0}}, nil
	}
	reward := 0.0
	if (action[0] == 1) == (r.bit == 1) {
		reward = 1
	}
	return env.Step{Observation: []float64{0}, Reward: reward, Terminated: true}, nil
}

// Stacking the last two observations gives the policy the bit at the second
// step, so DQN reaches a near-perfect score; without it the score is at chance.
func TestDQNNeedsStackedObservationsForMemory(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for a few seconds")
	}
	cfg := Config{TotalSteps: 20000, Huber: -1, EpsilonSteps: 5000, Warmup: 500, BatchSize: 32, Seed: 1}
	run := func(e env.Env) float64 {
		t.Helper()
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), e, Greedy(res.Q), eval.Config{Episodes: 400, Seed: 7})
		if err != nil {
			t.Fatal(err)
		}
		return sum.MeanReturn
	}

	plain := run(&recall{})
	stacked, err := env.Stack(&recall{}, 2)
	if err != nil {
		t.Fatal(err)
	}
	withStack := run(stacked)
	t.Logf("without stacking %.3f, with stacking %.3f", plain, withStack)
	if withStack < 0.9 {
		t.Errorf("with the last two observations the score is %.3f, want at least 0.9", withStack)
	}
	if plain > 0.65 {
		t.Errorf("without memory the score is %.3f, want chance (about 0.5)", plain)
	}
}
