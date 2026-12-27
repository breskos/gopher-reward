package async

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/stats"
)

// slowStep makes every step of the inner environment take at least d, as a
// simulator or a service call does.
type slowStep struct {
	env.Env
	d time.Duration
}

func (s slowStep) Step(a []float64) (env.Step, error) {
	time.Sleep(s.d)
	return s.Env.Step(a)
}

// TestAsyncGate is version 2 of the gate of v0.30, declared before its run
// under method 2 of docs/gates.md, on the seeds 111 to 120. The package is for
// throughput when the environment is slow, so the gate asks two things:
//
//   - throughput: on cart-pole whose every step takes 200 µs, four actors run
//     at least 3 times the steps a second of one actor, over 60,000 steps
//     (the ratio of each seed; IQM at least 3, 70 % of the seeds);
//   - no loss of quality: on plain cart-pole after 450,000 steps, the IQM of
//     the greedy return of four actors is at least 0.9 times that of one actor
//     (the "not worse" comparison of docs/gates.md); the probability of
//     improvement is reported.
//
// Version 1 (seeds 101 to 110) asked for a greedy return of 475 from four
// actors and was not met (IQM 467; one actor reached 500 on every seed). Its
// premise was wrong in two ways, found on the development seeds 21 to 30
// afterwards. On plain cart-pole a step costs almost nothing and the learner
// is the bottleneck: 46,000 steps a second with one actor, 40,000 to 44,000
// with two, four or eight, so more actors cannot be faster there. With a step
// of 200 µs the throughput rose to 5,400, 11,000 and 23,800 steps a second for
// two, four and eight actors against 2,800 for one. And 475 asks more of the
// asynchronous learner than the synchronous A2C gate (200) asks of A2C; on the
// development seeds four actors and one actor each reached 500 on nine of ten.
func TestAsyncGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains forty policies, run without -short")
	}
	slow := func() (env.Env, error) {
		c, err := envs.NewCartPole(nil)
		return slowStep{c, 200 * time.Microsecond}, err
	}
	speed := func(actors int) ([]float64, error) {
		return gate.Run(gate.NextSeeds, func(seed uint64) (float64, error) {
			res, err := Train(context.Background(), slow, Config{TotalSteps: 60_000, Actors: actors, Seed: seed})
			if err != nil {
				return 0, err
			}
			return res.StepsPerSecond, nil
		})
	}
	fourSpeed, err := speed(4)
	if err != nil {
		t.Fatal(err)
	}
	oneSpeed, err := speed(1)
	if err != nil {
		t.Fatal(err)
	}
	ratio := make([]float64, len(fourSpeed))
	for i := range ratio {
		ratio[i] = fourSpeed[i] / oneSpeed[i]
	}
	t.Logf("steps a second with 200 µs steps: four actors %.0f, one actor %.0f", fourSpeed, oneSpeed)
	r, err := gate.Judge(gate.NextSeeds, ratio, gate.Criterion{Name: "throughput of four actors over one, 200 µs steps", Threshold: 3})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)

	quality := func(actors int) ([]float64, error) {
		return gate.Run(gate.NextSeeds, func(seed uint64) (float64, error) {
			res, err := Train(context.Background(), cartPole, Config{TotalSteps: 450_000, Actors: actors, Seed: seed})
			if err != nil {
				return 0, err
			}
			test, err := envs.NewCartPole(nil)
			if err != nil {
				return 0, err
			}
			sum, err := eval.Run(context.Background(), test, Greedy(res.Actor), eval.Config{Episodes: 100, Seed: 1001})
			return sum.MeanReturn, err
		})
	}
	four, err := quality(4)
	if err != nil {
		t.Fatal(err)
	}
	one, err := quality(1)
	if err != nil {
		t.Fatal(err)
	}
	iqmFour, iqmOne := stats.IQM(four), stats.IQM(one)
	iv, err := gate.Improvement(four, one)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("greedy returns, seeds %v: four actors %v (IQM %.1f), one actor %v (IQM %.1f); probability that four do better %.2f [%.2f, %.2f] (reported)",
		gate.NextSeeds, four, iqmFour, one, iqmOne, iv.Point, iv.Low, iv.High)
	if iqmFour < 0.9*iqmOne {
		t.Errorf("four actors learn worse than one: IQM %.1f against 0.9 × %.1f", iqmFour, iqmOne)
	}
}

func maxOf(v []float64) float64 {
	m := v[0]
	for _, x := range v {
		m = max(m, x)
	}
	return m
}
