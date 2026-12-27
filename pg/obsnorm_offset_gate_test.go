package pg

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/space"
)

// offsetObs adds shift to every observation of the inner environment. The
// dynamics are the same; the inputs are far from zero.
type offsetObs struct {
	inner env.Env
	shift float64
	box   space.Box
}

func newOffsetObs(inner env.Env, shift float64) (env.Env, error) {
	b := inner.ObservationSpace().(space.Box)
	low, high := make([]float64, b.Dim()), make([]float64, b.Dim())
	for i := range low {
		low[i] = b.Low()[i] + shift
		high[i] = b.High()[i] + shift
	}
	box, err := space.NewBox(low, high)
	if err != nil {
		return nil, err
	}
	return &offsetObs{inner: inner, shift: shift, box: box}, nil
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
// Version 2, declared before the run under method 2 of docs/gates.md: PPO for
// 100,000 steps on the confirmation seeds, greedy evaluation over 100 episodes
// with the evaluation seed 1001. Clauses, each judged by IQM and a share of 70 %:
//   - without normalization the shifted cart-pole returns at most 490 (the
//     normalization is needed; the solved score is 500);
//   - with normalization (frozen after training) it reaches at least 90 % of
//     the unshifted run on the same seed (the ratio of the two returns).
//
// Version 1 ran on seeds 1 to 3 and was met; its result is in docs/gates.md.
// The test is skipped under -short.
func TestObservationOffsetGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains thirty policies, run without -short")
	}
	const shift = 100
	type offsetRun struct{ raw, ratio float64 }
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (offsetRun, error) {
		train := func(e env.Env) (*Result, error) {
			return Train(context.Background(), e, Config{Method: PPO, TotalSteps: 100000, Seed: seed}, nil)
		}
		plain, err := envs.NewCartPole(nil)
		if err != nil {
			return offsetRun{}, err
		}
		res, err := train(plain)
		if err != nil {
			return offsetRun{}, err
		}
		reference, err := evalReturn(plain, Greedy(res.Actor))
		if err != nil {
			return offsetRun{}, err
		}

		shifted, err := newOffsetObs(plain, shift)
		if err != nil {
			return offsetRun{}, err
		}
		if res, err = train(shifted); err != nil {
			return offsetRun{}, err
		}
		raw, err := evalReturn(shifted, Greedy(res.Actor))
		if err != nil {
			return offsetRun{}, err
		}

		stats, err := env.NewObsStats(shifted.ObservationSpace().(space.Box).Dim())
		if err != nil {
			return offsetRun{}, err
		}
		learning, err := env.NormalizeObs(shifted, stats, 0)
		if err != nil {
			return offsetRun{}, err
		}
		if res, err = train(learning); err != nil {
			return offsetRun{}, err
		}
		stats.Freeze()
		frozen, err := env.NormalizeObs(shifted, stats, 0)
		if err != nil {
			return offsetRun{}, err
		}
		normalized, err := evalReturn(frozen, Greedy(res.Actor))
		if err != nil {
			return offsetRun{}, err
		}
		return offsetRun{raw: raw, ratio: normalized / reference}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	raw, ratio := make([]float64, len(runs)), make([]float64, len(runs))
	for i, r := range runs {
		raw[i], ratio[i] = r.raw, r.ratio
	}
	assertGate(t, raw, gate.Criterion{Name: "shifted cart-pole without normalization", Threshold: 490, AtMost: true})
	assertGate(t, ratio, gate.Criterion{Name: "normalized return over the unshifted return", Threshold: 0.9})
}
