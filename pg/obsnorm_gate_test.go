package pg

import (
	"context"
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/space"
)

// scaledObs multiplies observation i of the inner environment by factors[i].
// The dynamics are the same; only the scales of the inputs change.
type scaledObs struct {
	inner   env.Env
	factors []float64
	box     space.Box
}

func newScaledObs(inner env.Env, factors []float64) (env.Env, error) {
	b := inner.ObservationSpace().(space.Box)
	if len(factors) != b.Dim() {
		return nil, fmt.Errorf("%d factors for %d observations", len(factors), b.Dim())
	}
	low, high := make([]float64, b.Dim()), make([]float64, b.Dim())
	for i := range low {
		low[i] = b.Low()[i] * factors[i]
		high[i] = b.High()[i] * factors[i]
	}
	box, err := space.NewBox(low, high)
	if err != nil {
		return nil, err
	}
	return &scaledObs{inner: inner, factors: factors, box: box}, nil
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
		out[i] = v * s.factors[i]
	}
	return out
}

// TestObservationNormalizationGate is the scaling gate of v0.23, version 2,
// declared before its run under method 2 of docs/gates.md. The cart-pole
// observations are scaled unequally: the position and velocity of the cart by
// 1000, the angle and angular velocity of the pole by 0.001. PPO for 100,000
// steps on the confirmation seeds, greedy evaluation over 100 episodes with the
// evaluation seed 1001. Clauses, each judged by IQM and a share of 70 %:
//   - without normalization the scaled cart-pole returns at most 490 (the
//     normalization is needed; the solved score is 500);
//   - with normalization (frozen after training) it reaches at least 90 % of
//     the unscaled run on the same seed (the ratio of the two returns).
//
// Version 1 scaled every observation by 1000 on seeds 1 to 3. Its first clause
// was not met: PPO solves that task without normalization too, so its premise
// was wrong; its result is in docs/gates.md. On the development seeds 21 to 24
// the unequal scales gave about 40 without normalization and 500 with it. The
// test is skipped under -short.
func TestObservationNormalizationGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains thirty policies, run without -short")
	}
	factors := []float64{1000, 1000, 0.001, 0.001}
	type scaledRun struct{ raw, ratio float64 }
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (scaledRun, error) {
		train := func(e env.Env) (*Result, error) {
			return Train(context.Background(), e, Config{Method: PPO, TotalSteps: 100000, Seed: seed})
		}
		plain, err := envs.NewCartPole(nil)
		if err != nil {
			return scaledRun{}, err
		}
		res, err := train(plain)
		if err != nil {
			return scaledRun{}, err
		}
		reference, err := evalReturn(plain, Greedy(res.Actor))
		if err != nil {
			return scaledRun{}, err
		}

		scaled, err := newScaledObs(plain, factors)
		if err != nil {
			return scaledRun{}, err
		}
		if res, err = train(scaled); err != nil {
			return scaledRun{}, err
		}
		raw, err := evalReturn(scaled, Greedy(res.Actor))
		if err != nil {
			return scaledRun{}, err
		}

		stats, err := env.NewObsStats(scaled.ObservationSpace().(space.Box).Dim())
		if err != nil {
			return scaledRun{}, err
		}
		learning, err := env.NormalizeObs(scaled, stats, 0)
		if err != nil {
			return scaledRun{}, err
		}
		if res, err = train(learning); err != nil {
			return scaledRun{}, err
		}
		stats.Freeze()
		frozen, err := env.NormalizeObs(scaled, stats, 0)
		if err != nil {
			return scaledRun{}, err
		}
		normalized, err := evalReturn(frozen, Greedy(res.Actor))
		if err != nil {
			return scaledRun{}, err
		}
		return scaledRun{raw: raw, ratio: normalized / reference}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, ratio := make([]float64, len(runs)), make([]float64, len(runs))
	for i, r := range runs {
		raw[i], ratio[i] = r.raw, r.ratio
	}
	assertGate(t, raw, gate.Criterion{Name: "unequally scaled cart-pole without normalization", Threshold: 490, AtMost: true})
	assertGate(t, ratio, gate.Criterion{Name: "normalized return over the unscaled return", Threshold: 0.9})
}
