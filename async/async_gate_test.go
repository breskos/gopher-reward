package async

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// TestAsyncGate is the gate of v0.30, declared before the run under method 2
// of docs/gates.md. The asynchronous learner with four actors (the defaults)
// trains on cart-pole for 450,000 steps, 1.5 times the 300,000 steps of the
// synchronous A2C gate (pg.TestA2CGate, whose greedy return had an IQM of 439
// under method 2), on each confirmation seed. The score is the greedy return
// over 100 episodes (evaluation seed 1001). The gate passes when the IQM is at
// least 475 and at least 70 % of the seeds are. The same runs with one actor
// are reported with the throughput and the policy lag of both; the throughput
// is not judged, since it depends on the machine and the ten runs share it.
// On the development seeds 1 to 3 four actors reached 500 on all three, one
// actor 500, 304 and 500; both ran at about 30,000 steps a second.
func TestAsyncGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	type out struct{ ret, perSecond, meanLag, maxLag float64 }
	scores := func(actors int) ([]out, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (out, error) {
			res, err := Train(context.Background(), cartPole, Config{TotalSteps: 450_000, Actors: actors, Seed: seed})
			if err != nil {
				return out{}, err
			}
			test, err := envs.NewCartPole(nil)
			if err != nil {
				return out{}, err
			}
			sum, err := eval.Run(context.Background(), test, Greedy(res.Actor), eval.Config{Episodes: 100, Seed: 1001})
			return out{sum.MeanReturn, res.StepsPerSecond, res.MeanLag, float64(res.MaxLag)}, err
		})
	}
	four, err := scores(4)
	if err != nil {
		t.Fatal(err)
	}
	one, err := scores(1)
	if err != nil {
		t.Fatal(err)
	}
	pick := func(os []out, f func(out) float64) []float64 {
		v := make([]float64, len(os))
		for i, o := range os {
			v[i] = f(o)
		}
		return v
	}
	ret := func(o out) float64 { return o.ret }
	t.Logf("greedy returns, seeds %v: four actors %v, one actor %v (reported)", gate.ConfirmSeeds, pick(four, ret), pick(one, ret))
	t.Logf("median steps a second: four actors %.0f, one actor %.0f; median mean lag %.2f and %.2f, largest lag %.0f and %.0f (reported)",
		gate.Median(pick(four, func(o out) float64 { return o.perSecond })), gate.Median(pick(one, func(o out) float64 { return o.perSecond })),
		gate.Median(pick(four, func(o out) float64 { return o.meanLag })), gate.Median(pick(one, func(o out) float64 { return o.meanLag })),
		maxOf(pick(four, func(o out) float64 { return o.maxLag })), maxOf(pick(one, func(o out) float64 { return o.maxLag })))
	r, err := gate.Judge(gate.ConfirmSeeds, pick(four, ret), gate.Criterion{Name: "greedy cart-pole return of the asynchronous learner, four actors, 450,000 steps", Threshold: 475})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

func maxOf(v []float64) float64 {
	m := v[0]
	for _, x := range v {
		m = max(m, x)
	}
	return m
}
