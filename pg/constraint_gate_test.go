package pg

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// Gate settings. The cost is a step above 4 rad/s; the limit is 40 per episode of
// 200 steps. The threshold was chosen after looking at the speeds of the
// unconstrained policy on seeds 1 and 2 (it is exceeded on 41 to 50 % of the
// steps there, and 6 rad/s is never exceeded); seed 3 was not looked at before.
const (
	costSpeed      = 4.0
	costLimit      = 40.0
	gateEpisodeLen = 200
	gateSteps      = 200000
)

// pendulumWithCost returns a 200-step pendulum that reports the cost of the
// high angular speed.
func pendulumWithCost(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	tl, err := env.TimeLimit(p, gateEpisodeLen)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.WithCost(tl, func(obs []float64) float64 {
		if math.Abs(obs[2]) > costSpeed {
			return 1
		}
		return 0
	})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// lastFifth returns the mean episode cost and the mean episode return over the
// updates in the last 20 % of training.
func lastFifth(t *testing.T, cfg Config) (cost, ret float64) {
	t.Helper()
	var costs, rets []float64
	_, err := Train(context.Background(), pendulumWithCost(t), cfg, func(it Iteration) {
		if it.Steps >= gateSteps*4/5 {
			if !math.IsNaN(it.Cost) {
				costs = append(costs, it.Cost)
			}
			if !math.IsNaN(it.MeanReturn) {
				rets = append(rets, it.MeanReturn)
			}
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	return mean(costs), mean(rets)
}

// TestConstraintGate runs PPO on the pendulum with and without the constraint on
// seeds 1 to 3. The gate has two clauses:
//   - the mean cost per episode in the last 20 % of training is at or below the
//     limit on every seed;
//   - the mean return in the same part of training is within 20 % of the
//     unconstrained run on the same seed.
//
// The test is skipped under -short; it trains six policies.
func TestConstraintGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains six policies, run without -short")
	}
	for seed := uint64(1); seed <= 3; seed++ {
		base := Config{Method: PPO, TotalSteps: gateSteps, Seed: seed}
		_, freeRet := lastFifth(t, base)

		constrained := base
		constrained.Constraint = &Constraint{Limit: costLimit}
		cost, ret := lastFifth(t, constrained)

		t.Logf("seed %d: last 20 %%: cost %.1f (limit %.0f), return %.1f unconstrained, %.1f constrained (%.1f %%)",
			seed, cost, costLimit, freeRet, ret, 100*(ret-freeRet)/math.Abs(freeRet))
		if cost > costLimit {
			t.Errorf("seed %d: mean cost %.1f in the last 20 %% of training is above the limit %.0f", seed, cost, costLimit)
		}
		if math.Abs(ret-freeRet) > 0.2*math.Abs(freeRet) {
			t.Errorf("seed %d: return %.1f is more than 20 %% from the unconstrained %.1f", seed, ret, freeRet)
		}
	}
}
