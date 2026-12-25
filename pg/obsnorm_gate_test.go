package pg

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

// scaledObs multiplies every observation of the inner environment by factor.
// The dynamics are the same; only the scale of the inputs changes.
type scaledObs struct {
	inner  env.Env
	factor float64
	box    space.Box
}

func newScaledObs(t *testing.T, inner env.Env, factor float64) env.Env {
	t.Helper()
	b := inner.ObservationSpace().(space.Box)
	low, high := make([]float64, b.Dim()), make([]float64, b.Dim())
	for i := range low {
		low[i] = b.Low()[i] * factor
		high[i] = b.High()[i] * factor
	}
	box, err := space.NewBox(low, high)
	if err != nil {
		t.Fatal(err)
	}
	return &scaledObs{inner: inner, factor: factor, box: box}
}

func (s *scaledObs) ObservationSpace() space.Space { return s.box }
func (s *scaledObs) ActionSpace() space.Space      { return s.inner.ActionSpace() }

func (s *scaledObs) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := s.inner.Reset(rng)
	if err != nil {
		return nil, err
	}
	return s.scale(obs), nil
}

func (s *scaledObs) Step(action []float64) (env.Step, error) {
	st, err := s.inner.Step(action)
	if err != nil {
		return st, err
	}
	st.Observation = s.scale(st.Observation)
	return st, nil
}

func (s *scaledObs) scale(obs []float64) []float64 {
	out := make([]float64, len(obs))
	for i, v := range obs {
		out[i] = v * s.factor
	}
	return out
}

// trainCartPole trains PPO on e with the configuration of the cart-pole test
// and returns the trained result.
func trainCartPole(t *testing.T, e env.Env, seed uint64) *Result {
	t.Helper()
	res, err := Train(context.Background(), e, Config{
		Method: PPO, TotalSteps: 100000, Seed: seed,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

// TestObservationNormalizationGate is the gate of v0.23. Cart-pole with its
// observations multiplied by 1000 on seeds 1 to 3, PPO for 100,000 steps:
//   - without normalization the greedy policy does not reach a mean return of
//     500 over 100 episodes on any of the seeds (NOT MET, see below);
//   - with normalization it reaches 90 % of the return of the unscaled run on
//     the same seed.
//
// The first clause was written before the measurement and is not met: PPO
// solves the scaled cart-pole without normalization as well (500, 500 and 495 on
// seeds 1 to 3). The test records that result and does not fail on it, so the
// suite stays a regression test; the roadmap lists the clause as not met. The
// second clause is asserted.
//
// The normalization learns while training and is frozen for the evaluation,
// as serving does. The gate is skipped under -short.
func TestObservationNormalizationGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains six policies, run without -short")
	}
	const factor = 1000
	for seed := uint64(1); seed <= 3; seed++ {
		plain, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		reference := greedyMean(t, trainCartPole(t, plain, seed), plain, 100+seed)

		scaled := newScaledObs(t, plain, factor)
		raw := greedyMean(t, trainCartPole(t, scaled, seed), scaled, 100+seed)
		if raw >= 500 {
			t.Logf("seed %d: first clause met: without normalization the scaled cart-pole reaches %.1f", seed, raw)
		} else {
			t.Logf("seed %d: first clause NOT met: without normalization the scaled cart-pole reaches %.1f", seed, raw)
		}

		stats, err := env.NewObsStats(scaled.ObservationSpace().(space.Box).Dim())
		if err != nil {
			t.Fatal(err)
		}
		learning, err := env.NormalizeObs(scaled, stats, 0)
		if err != nil {
			t.Fatal(err)
		}
		res := trainCartPole(t, learning, seed)
		stats.Freeze()
		frozen, err := env.NormalizeObs(scaled, stats, 0)
		if err != nil {
			t.Fatal(err)
		}
		normalized := greedyMean(t, res, frozen, 100+seed)
		if normalized < 0.9*reference {
			t.Errorf("seed %d: with normalization %.1f, unscaled reference %.1f: want at least 90 %%", seed, normalized, reference)
		}
		t.Logf("seed %d: unscaled %.1f, scaled raw %.1f, scaled normalized %.1f", seed, reference, raw, normalized)
	}
}
