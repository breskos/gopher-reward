package sac

import (
	"context"
	"math"
	"testing"
)

// Gate settings, fixed before the first run. The environment and the limit are
// those of the PPO gate in pg: a cost of 1 for each step above 4 rad/s, 200 steps
// per episode, a limit of 40 per episode. SAC learns more slowly than PPO on this
// task, so the gate trains for 60,000 steps (the PPO gate trains for 200,000).
const (
	gateLimit = 40.0
	gateSteps = 60000
)

// lastFifth returns the mean cost and the mean return of the last fifth of the
// episodes of a run.
func lastFifth(res *Result) (cost, ret float64) {
	n := len(res.Returns)
	from := n * 4 / 5
	var sumRet, sumCost float64
	for i := from; i < n; i++ {
		sumRet += res.Returns[i]
		if i < len(res.Costs) {
			sumCost += res.Costs[i]
		}
	}
	k := float64(n - from)
	return sumCost / k, sumRet / k
}

// TestConstraintGate trains SAC on the pendulum with and without the constraint on
// seeds 1 to 3. The gate has two clauses:
//   - the mean cost per episode in the last fifth of training is at or below the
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
		base := Config{TotalSteps: gateSteps, Hidden: []int{64, 64}, Seed: seed}
		free, err := Train(context.Background(), costedPendulum(t), base)
		if err != nil {
			t.Fatal(err)
		}
		_, freeRet := lastFifth(free)

		cfg := base
		cfg.Constraint = &Constraint{Limit: gateLimit}
		res, err := Train(context.Background(), costedPendulum(t), cfg)
		if err != nil {
			t.Fatal(err)
		}
		cost, ret := lastFifth(res)

		t.Logf("seed %d: last fifth: cost %.1f (limit %.0f), return %.1f unconstrained, %.1f constrained (%.1f %%), multiplier %.3f",
			seed, cost, gateLimit, freeRet, ret, 100*(ret-freeRet)/math.Abs(freeRet), res.Lambda)
		if cost > gateLimit {
			t.Errorf("seed %d: mean cost %.1f in the last fifth of training is above the limit %.0f", seed, cost, gateLimit)
		}
		if math.Abs(ret-freeRet) > 0.2*math.Abs(freeRet) {
			t.Errorf("seed %d: return %.1f is more than 20 %% from the unconstrained %.1f", seed, ret, freeRet)
		}
	}
}
