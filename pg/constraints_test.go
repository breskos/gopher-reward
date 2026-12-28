package pg

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

// cartPoleTwoCosts is cart-pole with two costs per step: 1 while the cart is
// right of the centre and 1 while it is left of it.
func cartPoleTwoCosts(t *testing.T) env.Env {
	t.Helper()
	e, err := env.WithCosts(mustCartPole(t), 2, func(_, obs []float64) []float64 {
		c := []float64{0, 0}
		if obs[0] > 0 {
			c[0] = 1
		} else {
			c[1] = 1
		}
		return c
	})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// With one constraint in Constraints a run is the run of Constraint, bit for
// bit: the same set of one.
func TestOneOfConstraintsIsConstraint(t *testing.T) {
	cfg := smallConfig(PPO, 21)
	cfg.Constraint = &Constraint{Limit: 0, LearningRate: 0.5}
	one, err := Train(context.Background(), cartPoleCostAbove(t, 1e-9), cfg)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.WithCosts(mustCartPole(t), 1, func(_, obs []float64) []float64 {
		if math.Abs(obs[0]) > 1e-9 {
			return []float64{1}
		}
		return []float64{0}
	})
	if err != nil {
		t.Fatal(err)
	}
	list := cfg
	list.Constraint, list.Constraints = nil, []Constraint{{Limit: 0, LearningRate: 0.5}}
	got, err := Train(context.Background(), e, list)
	if err != nil {
		t.Fatal(err)
	}
	requireSameRun(t, one, got, cartPoleInputs)
	if got.Lambda != one.Lambda || len(got.Lambdas) != 1 || got.Lambdas[0] != one.Lambda {
		t.Fatalf("multipliers %v and %v", got.Lambdas, one.Lambda)
	}
}

// Each constraint has its own multiplier: the cost that exceeds its limit
// raises its multiplier, the one that cannot exceed its limit leaves its own
// at zero. Every method supports them; Progress reports every cost.
func TestEachConstraintHasItsMultiplier(t *testing.T) {
	for _, m := range []Method{PPO, A2C, TRPO} {
		cfg := smallConfig(m, 22)
		// Right of the centre may cost nothing; left may cost a whole episode.
		cfg.Constraints = []Constraint{{Limit: 0, LearningRate: 0.5}, {Limit: 1000, LearningRate: 0.5}}
		var its []Iteration
		cfg.Progress = func(it Iteration) { its = append(its, it) }
		res, err := Train(context.Background(), cartPoleTwoCosts(t), cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(res.Lambdas) != 2 || res.Lambdas[0] <= 0 || res.Lambdas[1] != 0 || res.Lambda != res.Lambdas[0] {
			t.Fatalf("%v: multipliers %v (Lambda %v)", m, res.Lambdas, res.Lambda)
		}
		last := its[len(its)-1]
		if len(last.Costs) != 2 || len(last.Lambdas) != 2 || last.Lambda != last.Lambdas[0] {
			t.Fatalf("%v: progress %+v", m, last)
		}
		if !math.IsNaN(last.Costs[0]) && last.Cost != last.Costs[0] {
			t.Fatalf("%v: Cost %v is not the first of %v", m, last.Cost, last.Costs)
		}
	}
}

// A run with two constraints resumes exactly from every checkpoint, and a
// checkpoint resumes only with as many constraints as it holds.
func TestConstraintsResumeExactly(t *testing.T) {
	cfg := smallConfig(PPO, 23)
	cfg.Constraints = []Constraint{{Limit: 0, LearningRate: 0.5}, {Limit: 3, KP: 0.5, Smoothing: 0.9}}
	full, cps := trainWithCheckpoints(t, cartPoleTwoCosts(t), cfg, 4)
	for _, cp := range cps {
		got, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, roundTrip(t, cp))
		if err != nil {
			t.Fatalf("resume from update %d: %v", cp.Updates(), err)
		}
		requireSameRun(t, full, got, cartPoleInputs)
		for k := range full.Lambdas {
			if got.Lambdas[k] != full.Lambdas[k] {
				t.Fatalf("multiplier %d after resume %v, want %v", k, got.Lambdas[k], full.Lambdas[k])
			}
		}
	}
	one := cfg
	one.Constraints = nil
	one.Constraint = &Constraint{Limit: 0, LearningRate: 0.5}
	if _, err := Resume(context.Background(), cartPoleWithCost(t), one, cps[0]); err == nil {
		t.Error("a checkpoint of two constraints resumed with one")
	}
	none := cfg
	none.Constraints = nil
	if _, err := Resume(context.Background(), mustCartPole(t), none, cps[0]); err == nil {
		t.Error("a checkpoint of two constraints resumed without any")
	}
	bad := *cps[0]
	bad.extraCosts = append([]costFile(nil), cps[0].extraCosts...)
	bad.extraCosts[0].EpisodeCost = -1
	if _, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, &bad); err == nil {
		t.Error("a negative episode cost of the second constraint was accepted")
	}
	bad.extraCosts[0].EpisodeCost, bad.extraCosts[0].CostCritic = 0, []byte("x")
	if _, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, &bad); err == nil {
		t.Error("a broken cost critic of the second constraint was accepted")
	}
	bad.extraCosts[0].CostCritic, bad.extraCosts[0].CostOpt = cps[0].extraCosts[0].CostCritic, []byte("x")
	if _, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, &bad); err == nil {
		t.Error("a broken cost optimizer of the second constraint was accepted")
	}
	bad.extraCosts[0].CostOpt, bad.extraCosts[0].Lambda = cps[0].extraCosts[0].CostOpt, 7
	if _, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, &bad); err == nil {
		t.Error("a multiplier that differs from its controller state was accepted")
	}
	bad.extraCosts[0].Lambda, bad.extraCosts[0].Dual.Lambda = math.NaN(), math.NaN()
	if _, err := Resume(context.Background(), cartPoleTwoCosts(t), cfg, &bad); err == nil {
		t.Error("a NaN multiplier was accepted")
	}
}

func TestConstraintsChecks(t *testing.T) {
	ctx := context.Background()
	both := smallConfig(PPO, 1)
	both.Constraint = &Constraint{Limit: 1}
	both.Constraints = []Constraint{{Limit: 1}}
	if _, err := Train(ctx, cartPoleTwoCosts(t), both); err == nil || !strings.Contains(err.Error(), "not both") {
		t.Errorf("Constraint and Constraints: %v", err)
	}
	bad := smallConfig(PPO, 1)
	bad.Constraints = []Constraint{{Limit: 1}, {Limit: -1}}
	if _, err := Train(ctx, cartPoleTwoCosts(t), bad); err == nil || !strings.Contains(err.Error(), "Constraints[1]") {
		t.Errorf("a bad second constraint: %v", err)
	}
	three := smallConfig(PPO, 1)
	three.Constraints = []Constraint{{Limit: 1}, {Limit: 1}, {Limit: 1}}
	if _, err := Train(ctx, cartPoleTwoCosts(t), three); err == nil || !strings.Contains(err.Error(), "one constraint per cost") {
		t.Errorf("three constraints for two costs: %v", err)
	}
	plain := smallConfig(PPO, 1)
	plain.Constraints = []Constraint{{Limit: 1}}
	if _, err := Train(ctx, mustCartPole(t), plain); err == nil || !strings.Contains(err.Error(), "env.WithCosts") {
		t.Errorf("an environment without costs: %v", err)
	}
}

// The second multiplier reaches the policy: with a tight second limit the actor
// differs from the run whose second limit never binds.
func TestTheSecondConstraintMovesTheActor(t *testing.T) {
	run := func(second float64) *Result {
		cfg := smallConfig(PPO, 24)
		cfg.Constraints = []Constraint{{Limit: 1e6, LearningRate: 0.5}, {Limit: second, LearningRate: 0.5}}
		res, err := Train(context.Background(), cartPoleTwoCosts(t), cfg)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	loose, tight := run(1e6), run(0)
	if loose.Lambdas[1] != 0 || !(tight.Lambdas[1] > 0) {
		t.Fatalf("second multipliers %v and %v", loose.Lambdas[1], tight.Lambdas[1])
	}
	a, _ := loose.Actor.Predict([]float64{0.1, 0, 0, 0})
	b, _ := tight.Actor.Predict([]float64{0.1, 0, 0, 0})
	if a[0] == b[0] {
		t.Fatal("the tight second constraint left the actor as it was")
	}
}
