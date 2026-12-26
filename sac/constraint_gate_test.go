package sac

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/stats"
)

// The constrained SAC gate, version 2, declared before its run (method 2 of
// docs/gates.md).
//
// Task: the pendulum with 200 steps per episode and the cost |u|/2 per step,
// the share of the largest torque the step uses. Less torque swings the rod up
// more slowly, so the limit trades cost against return instead of making the
// task impossible.
//
// Chosen on the development seeds 4 to 6 (60,000 steps): without the limit the
// last-fifth cost is 60 to 97 per episode; with the limit 40 and the PID
// controller below it is 38.4 to 39.7 with the multiplier above zero and the
// return unchanged; with the limit 20 the return falls by a factor of two to
// four. Version 1 used a cost of 1 per step above 4 rad/s; that cost cannot be
// lowered much without giving up the swing-up (the rod needs about 7.7 rad/s at
// the bottom), so its limits either did not bind (40) or could not be kept (4
// to 9). Its results are in docs/gates.md.
//
// Clauses, over the confirmation seeds 101 to 110, each with the pass rule of
// package gate (IQM and 70 % of the seeds):
// Every score is the mean over the last fifth of the episodes of a run, read by
// gate.Record from the environment, the same way with and without the limit.
//
//   - the limit binds: the last-fifth cost of the unconstrained runs is at least
//     the limit;
//   - cost: the last-fifth cost of the constrained runs is at most the limit;
//   - return: the last-fifth return of the constrained runs, normalized per seed
//     to 0 at the zero action and 1 at the IQM of the unconstrained returns, is
//     at least 0.8.
const (
	gateLimit           = 40.0
	gateSteps           = 60_000
	gateReturnThreshold = 0.8
)

// gateConstraint is the controller chosen on the development seeds.
func gateConstraint() *Constraint {
	return &Constraint{Limit: gateLimit, LearningRate: 0.01, KP: 0.5, Smoothing: 0.9}
}

// torquePendulum is the gate's task: the 200-step pendulum with the cost |u|/2.
func torquePendulum(t testing.TB) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	tl, err := env.TimeLimit(p, 200)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.WithActionCost(tl, func(a, _ []float64) float64 { return math.Min(math.Abs(a[0]), 2) / 2 })
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// recordedRun trains cfg on the gate's task through a recorder and returns the
// mean cost and return of the last fifth of the episodes. The recorder reads the
// costs of a run without a constraint too, which [Result.Costs] does not hold.
func recordedRun(t *testing.T, cfg Config) (cost, ret, lambda float64, err error) {
	rec := gate.Record(torquePendulum(t))
	res, err := Train(context.Background(), rec, cfg)
	if err != nil {
		return 0, 0, 0, err
	}
	return gate.LastFifth(rec.Costs), gate.LastFifth(rec.Returns), res.Lambda, nil
}

// zeroActionReturn is the mean return of the zero torque over 20 episodes.
func zeroActionReturn(t *testing.T) float64 {
	e := torquePendulum(t)
	rng := rand.New(rand.NewPCG(1001, 1))
	total := 0.0
	for range 20 {
		if _, err := e.Reset(rng); err != nil {
			t.Fatal(err)
		}
		for {
			st, err := e.Step([]float64{0})
			if err != nil {
				t.Fatal(err)
			}
			total += st.Reward
			if st.Done() {
				break
			}
		}
	}
	return total / 20
}

type gateRun struct {
	freeCost, freeRet float64
	cost, ret, lambda float64
}

// TestConstraintGate trains SAC with and without the constraint on the
// confirmation seeds. It is skipped under -short; it trains twenty policies.
func TestConstraintGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (gateRun, error) {
		var r gateRun
		base := Config{TotalSteps: gateSteps, Hidden: []int{64, 64}, Seed: seed}
		var err error
		if r.freeCost, r.freeRet, _, err = recordedRun(t, base); err != nil {
			return r, err
		}
		cfg := base
		cfg.Constraint = gateConstraint()
		r.cost, r.ret, r.lambda, err = recordedRun(t, cfg)
		return r, err
	})
	if err != nil {
		t.Fatal(err)
	}
	judgeConstrained(t, runs, zeroActionReturn(t))
}

// judgeConstrained applies the three clauses of the gate to the runs.
func judgeConstrained(t *testing.T, runs []gateRun, zero float64) {
	t.Helper()
	n := len(runs)
	freeCost, freeRet := make([]float64, n), make([]float64, n)
	cost, norm := make([]float64, n), make([]float64, n)
	for i, r := range runs {
		freeCost[i], freeRet[i], cost[i] = r.freeCost, r.freeRet, r.cost
		t.Logf("seed %d: unconstrained cost %.1f, return %.1f; constrained cost %.1f, return %.1f, multiplier %.3f",
			gate.ConfirmSeeds[i], r.freeCost, r.freeRet, r.cost, r.ret, r.lambda)
	}
	best := stats.IQM(freeRet)
	for i, r := range runs {
		v, err := stats.Normalize(r.ret, zero, best)
		if err != nil {
			t.Fatal(err)
		}
		norm[i] = v
	}
	t.Logf("zero-action return %.1f, IQM of the unconstrained returns %.1f", zero, best)
	for _, c := range []struct {
		scores []float64
		crit   gate.Criterion
	}{
		{freeCost, gate.Criterion{Name: "the limit binds: unconstrained cost", Threshold: gateLimit}},
		{cost, gate.Criterion{Name: "constrained cost", Threshold: gateLimit, AtMost: true}},
		{norm, gate.Criterion{Name: "constrained return, normalized", Threshold: gateReturnThreshold}},
	} {
		r, err := gate.Judge(gate.ConfirmSeeds, c.scores, c.crit)
		if err != nil {
			t.Fatal(err)
		}
		gate.Assert(t, r)
	}
}
