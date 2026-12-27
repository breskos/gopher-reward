package offline

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// TestMARWILGate is the gate of v0.28, declared before the run under method 2
// of docs/gates.md. For every confirmation seed a log of 200 episodes of
// uniformly random cart-pole play is recorded (the log of the v0.12 gate, with
// the seed as its seed). Behaviour cloning and MARWIL with the default settings
// train on the same log for 4,000 steps; both are scored greedily over 50
// episodes with the evaluation seed 1001. The score of a seed is MARWIL's return
// divided by cloning's. The gate passes when the IQM of the ratio is at least 2
// and at least 70 % of the seeds reach 2. On the development logs 2 to 4 the
// ratios were 2.1, 6.3 and 16 with the default β of 1.
func TestMARWILGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	sp, err := space.NewDiscrete(2)
	if err != nil {
		t.Fatal(err)
	}
	ratios, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		data, err := randomCartPole(200, seed)
		if err != nil {
			return 0, err
		}
		ctx := context.Background()
		bc, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: 4000, Seed: seed})
		if err != nil {
			return 0, err
		}
		m, err := MARWIL(ctx, data, sp, MARWILConfig{TotalSteps: 4000, Seed: seed})
		if err != nil {
			return 0, err
		}
		score := func(c *Cloned) (float64, error) {
			e, err := envs.NewCartPole(nil)
			if err != nil {
				return 0, err
			}
			sum, err := eval.Run(ctx, e, func(o []float64) []float64 { a, _ := c.Act(o); return a }, eval.Config{Episodes: 50, Seed: 1001})
			return sum.MeanReturn, err
		}
		b, err := score(bc)
		if err != nil {
			return 0, err
		}
		w, err := score(m)
		if err != nil {
			return 0, err
		}
		t.Logf("seed %d: cloning %.1f, MARWIL %.1f", seed, b, w)
		return w / b, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, ratios, gate.Criterion{Name: "MARWIL return over cloning's on random cart-pole play", Threshold: 2})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

// randomCartPole is randomCartPoleLog without a testing.T, for the gate's
// goroutines.
func randomCartPole(episodes int, seed uint64) ([]transition.Transition, error) {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []transition.Transition
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			return nil, err
		}
		for {
			a := rng.IntN(2)
			st, err := e.Step([]float64{float64(a)})
			if err != nil {
				return nil, err
			}
			out = append(out, transition.Transition{
				State: obs, Action: []float64{float64(a)}, Reward: st.Reward,
				NextState: st.Observation, Done: st.Terminated, Probability: 0.5,
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return out, nil
}
