package pg

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/stats"
)

// The constrained PPO gate, version 3, declared before its run (method 2 of
// docs/gates.md).
//
// Task: cart-pole with the cost |x| per step, the distance of the cart from the
// centre; a policy that balances the pole may still drift, and the limit asks
// it to stay near the middle. PPO trains for 150,000 steps with the limit 10
// and the PID controller below, and without a limit on the same seed.
//
// Score: the final policy, acting greedily, over 50 evaluation episodes (seed
// 1001), read by gate.Record: the mean cost and the mean return per episode.
// Version 2 scored the last fifth of the training episodes of the stochastic
// policy; its cost clauses were met and its return clause was not (IQM 0.78 of
// 0.8 required), see docs/gates.md. Version 3 scores the policy a user deploys,
// on the seeds gate.NextSeeds, since version 2 spent gate.ConfirmSeeds.
//
// Chosen on the development seeds 4 to 9, before either confirmation run:
// without the limit the evaluation cost is 9.2 to 102.6 per episode (above 10
// on five of six seeds); with the limit 10 it is 2.8 to 9.8, and the return is
// 500 on every seed.
//
// Clauses, over gate.NextSeeds (111 to 120), each with the pass rule of package
// gate (IQM and 70 % of the seeds):
//   - the limit binds: the evaluation cost of the unconstrained policy is at
//     least the limit;
//   - cost: the evaluation cost of the constrained policy is at most the limit;
//   - return: the evaluation return of the constrained policy, normalized per
//     seed to 0 at the return of always pushing left and 1 at the IQM of the
//     unconstrained returns, is at least 0.8.
const (
	gateLimit           = 10.0
	gateSteps           = 150_000
	gateReturnThreshold = 0.8
	gateEvalEpisodes    = 50
)

// gateConstraint is the controller chosen on the development seeds.
func gateConstraint() *Constraint {
	return &Constraint{Limit: gateLimit, LearningRate: 0.01, KP: 0.5, Smoothing: 0.9}
}

// centredCartPole is the gate's task: cart-pole with the cost |x| per step.
func centredCartPole() (env.Env, error) {
	c, err := envs.NewCartPole(nil)
	if err != nil {
		return nil, err
	}
	return env.WithCost(c, func(obs []float64) float64 { return math.Abs(obs[0]) })
}

// evaluatedRun trains cfg on the gate's task and returns the mean cost and the
// mean return of the final policy, acting greedily, over the evaluation episodes.
func evaluatedRun(cfg Config) (cost, ret, lambda float64, err error) {
	e, err := centredCartPole()
	if err != nil {
		return 0, 0, 0, err
	}
	res, err := Train(context.Background(), e, cfg, nil)
	if err != nil {
		return 0, 0, 0, err
	}
	if e, err = centredCartPole(); err != nil {
		return 0, 0, 0, err
	}
	rec := gate.Record(e)
	if _, err := eval.Run(context.Background(), rec, Greedy(res.Actor), eval.Config{Episodes: gateEvalEpisodes, Seed: 1001}); err != nil {
		return 0, 0, 0, err
	}
	return mean(rec.Costs), mean(rec.Returns), res.Lambda, nil
}

// pushLeftReturn is the mean return of always pushing left over 20 episodes.
func pushLeftReturn(t *testing.T) float64 {
	e, err := centredCartPole()
	if err != nil {
		t.Fatal(err)
	}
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

// TestConstraintGate trains PPO with and without the constraint on the
// confirmation seeds. It is skipped under -short; it trains twenty policies.
func TestConstraintGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	runs, err := gate.Run(gate.NextSeeds, func(seed uint64) (gateRun, error) {
		var r gateRun
		base := Config{Method: PPO, TotalSteps: gateSteps, Seed: seed}
		var err error
		if r.freeCost, r.freeRet, _, err = evaluatedRun(base); err != nil {
			return r, err
		}
		cfg := base
		cfg.Constraint = gateConstraint()
		r.cost, r.ret, r.lambda, err = evaluatedRun(cfg)
		return r, err
	})
	if err != nil {
		t.Fatal(err)
	}
	zero := pushLeftReturn(t)
	n := len(runs)
	freeCost, freeRet, cost, norm := make([]float64, n), make([]float64, n), make([]float64, n), make([]float64, n)
	for i, r := range runs {
		freeCost[i], freeRet[i], cost[i] = r.freeCost, r.freeRet, r.cost
		t.Logf("seed %d: unconstrained cost %.1f, return %.1f; constrained cost %.1f, return %.1f, final multiplier %.3f",
			gate.NextSeeds[i], r.freeCost, r.freeRet, r.cost, r.ret, r.lambda)
	}
	best := stats.IQM(freeRet)
	for i, r := range runs {
		if norm[i], err = stats.Normalize(r.ret, zero, best); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("push-left return %.1f, IQM of the unconstrained returns %.1f", zero, best)
	for _, c := range []struct {
		scores []float64
		crit   gate.Criterion
	}{
		{freeCost, gate.Criterion{Name: "the limit binds: unconstrained cost", Threshold: gateLimit}},
		{cost, gate.Criterion{Name: "constrained cost", Threshold: gateLimit, AtMost: true}},
		{norm, gate.Criterion{Name: "constrained return, normalized", Threshold: gateReturnThreshold}},
	} {
		r, err := gate.Judge(gate.NextSeeds, c.scores, c.crit)
		if err != nil {
			t.Fatal(err)
		}
		gate.Assert(t, r)
	}
}
