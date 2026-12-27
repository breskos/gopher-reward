package pg

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/space"
)

// The gates of the policy-gradient learners under method 2 of docs/gates.md:
// ten confirmation seeds (gate.ConfirmSeeds), the final policy scored over 100
// evaluation episodes with the evaluation seed 1001, and a pass when the IQM of
// the scores meets the threshold and at least 70 % of the seeds meet it on their
// own. Declared before the run (version 2 of each gate; version 1 asked for the
// threshold on seeds 1 to 3, its results are kept in docs/gates.md):
//
//   - PPO on cart-pole, 100,000 steps, default settings: greedy return ≥ 475.
//   - A2C on cart-pole, 300,000 steps, default settings: greedy return ≥ 200.
//     The guide calls A2C the weaker baseline (seed 2 reached 151 in a
//     development run); the claim is that it learns the task, random play
//     scores about 22.
//   - TRPO on cart-pole, 100,000 steps, rollouts of 2048, hidden 64 and 64:
//     greedy return ≥ 475.
//   - TRPO on the pendulum with the reward scaled by 0.1 for training, 200,000
//     steps, rollouts of 2048, hidden 64 and 64: the mean action on the
//     unscaled pendulum returns ≥ −200.
const (
	gateEvalSeed        = 1001
	learnerEvalEpisodes = 100
)

// evalReturn returns the mean return of policy on e over the gate's evaluation
// episodes.
func evalReturn(e env.Env, policy eval.Policy) (float64, error) {
	sum, err := eval.Run(context.Background(), e, policy, eval.Config{Episodes: learnerEvalEpisodes, Seed: gateEvalSeed})
	if err != nil {
		return 0, err
	}
	return sum.MeanReturn, nil
}

// cartPoleGateScores trains cfg on cart-pole on every confirmation seed and
// returns the greedy return of each.
func cartPoleGateScores(cfg Config) ([]float64, error) {
	return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			return 0, err
		}
		run := cfg
		run.Seed = seed
		res, err := Train(context.Background(), e, run, nil)
		if err != nil {
			return 0, err
		}
		return evalReturn(e, Greedy(res.Actor))
	})
}

func assertGate(t *testing.T, scores []float64, c gate.Criterion) {
	t.Helper()
	r, err := gate.Judge(gate.ConfirmSeeds, scores, c)
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

func TestPPOGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := cartPoleGateScores(Config{Method: PPO, TotalSteps: 100_000})
	if err != nil {
		t.Fatal(err)
	}
	assertGate(t, scores, gate.Criterion{Name: "PPO greedy return on cart-pole", Threshold: 475})
}

func TestA2CGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := cartPoleGateScores(Config{Method: A2C, TotalSteps: 300_000})
	if err != nil {
		t.Fatal(err)
	}
	assertGate(t, scores, gate.Criterion{Name: "A2C greedy return on cart-pole", Threshold: 200})
}

func TestTRPOCartPoleGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := cartPoleGateScores(Config{Method: TRPO, TotalSteps: 100_000, Rollout: 2048, Hidden: []int{64, 64}})
	if err != nil {
		t.Fatal(err)
	}
	assertGate(t, scores, gate.Criterion{Name: "TRPO greedy return on cart-pole", Threshold: 475})
}

func TestTRPOPendulumGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten policies, run without -short")
	}
	scores, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		pd, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		scaled, err := env.ScaleReward(pd, 0.1)
		if err != nil {
			return 0, err
		}
		res, err := Train(context.Background(), scaled, Config{Method: TRPO, TotalSteps: 200_000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}}, nil)
		if err != nil {
			return 0, err
		}
		ev, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		return evalReturn(ev, Mean(res.Actor, ev.ActionSpace().(space.Box)))
	})
	if err != nil {
		t.Fatal(err)
	}
	assertGate(t, scores, gate.Criterion{Name: "TRPO mean-action return on the pendulum", Threshold: -200})
}
