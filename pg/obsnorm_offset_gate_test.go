package pg

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

// offsetObs adds shift to every observation of the inner environment. The
// dynamics are the same; the inputs are far from zero.
type offsetObs struct {
	inner env.Env
	shift float64
	box   space.Box
}

func newOffsetObs(t *testing.T, inner env.Env, shift float64) env.Env {
	t.Helper()
	b := inner.ObservationSpace().(space.Box)
	low, high := make([]float64, b.Dim()), make([]float64, b.Dim())
	for i := range low {
		low[i] = b.Low()[i] + shift
		high[i] = b.High()[i] + shift
	}
	box, err := space.NewBox(low, high)
	if err != nil {
		t.Fatal(err)
	}
	return &offsetObs{inner: inner, shift: shift, box: box}
}

func (o *offsetObs) ObservationSpace() space.Space { return o.box }
func (o *offsetObs) ActionSpace() space.Space      { return o.inner.ActionSpace() }

func (o *offsetObs) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := o.inner.Reset(rng)
	if err != nil {
		return nil, err
	}
	return o.move(obs), nil
}

func (o *offsetObs) Step(action []float64) (env.Step, error) {
	st, err := o.inner.Step(action)
	if err != nil {
		return st, err
	}
	st.Observation = o.move(st.Observation)
	return st, nil
}

func (o *offsetObs) move(obs []float64) []float64 {
	out := make([]float64, len(obs))
	for i, v := range obs {
		out[i] = v + o.shift
	}
	return out
}

// TestObservationOffsetGate is a second, separately declared gate for the
// normalization of v0.23. The scaling gate (TestObservationNormalizationGate)
// does not hold: PPO solves the scaled cart-pole without normalization too. The
// offset is a harder input: the cart-pole observations are shifted by +100.
//
// Declared before the run: PPO for 100,000 steps on seeds 1 to 3, greedy
// evaluation over 100 episodes. Clauses:
//   - without normalization the shifted cart-pole reaches less than 500 on every
//     seed (the normalization is needed);
//   - with normalization (frozen after training) it reaches at least 90 % of the
//     unshifted run on the same seed.
//
// Seeds 1 and 2 were looked at in a one-off measurement before the gate was
// written; seed 3 was not. The test is skipped under -short.
func TestObservationOffsetGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains nine policies, run without -short")
	}
	const shift = 100
	for seed := uint64(1); seed <= 3; seed++ {
		plain, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		reference := greedyMean(t, trainCartPole(t, plain, seed), plain, 100+seed)

		shifted := newOffsetObs(t, plain, shift)
		raw := greedyMean(t, trainCartPole(t, shifted, seed), shifted, 100+seed)
		if raw >= 500 {
			t.Errorf("seed %d: without normalization the shifted cart-pole reaches %.1f, want below 500", seed, raw)
		}

		stats, err := env.NewObsStats(shifted.ObservationSpace().(space.Box).Dim())
		if err != nil {
			t.Fatal(err)
		}
		learning, err := env.NormalizeObs(shifted, stats, 0)
		if err != nil {
			t.Fatal(err)
		}
		res := trainCartPole(t, learning, seed)
		stats.Freeze()
		frozen, err := env.NormalizeObs(shifted, stats, 0)
		if err != nil {
			t.Fatal(err)
		}
		normalized := greedyMean(t, res, frozen, 100+seed)
		if normalized < 0.9*reference {
			t.Errorf("seed %d: with normalization %.1f, unshifted reference %.1f: want at least 90 %%", seed, normalized, reference)
		}
		t.Logf("seed %d: unshifted %.1f, shifted raw %.1f, shifted normalized %.1f", seed, reference, raw, normalized)
	}
}
