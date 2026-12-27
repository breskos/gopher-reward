package offline

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/ope"
	"github.com/breskos/gopher-reward/transition"
)

// banditEnv is a two-armed contextual bandit with a linear reward. Its reward
// depends on the action, so an estimate of the value of a policy is informative
// (in cart-pole the reward is 1 at every step, whatever the policy does).
func banditEnv(t *testing.T) *envs.ContextualBandit {
	t.Helper()
	e, err := envs.NewContextualBandit([][]float64{{1, 0}, {-0.5, 1}}, 0.2, nil)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// banditLog plays pol with ε-greedy exploration around the uniform policy, or with
// the ε-greedy version of pol when pol is not nil, and returns the transitions with
// the probability of each logged action.
func banditLog(t *testing.T, e *envs.ContextualBandit, pol func([]float64) int, eps float64, episodes int, seed uint64) []transition.Transition {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []transition.Transition
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		target := rng.IntN(2)
		if pol != nil {
			target = pol(obs)
		}
		a := target
		if rng.Float64() < eps {
			a = rng.IntN(2)
		}
		prob := eps / 2
		if a == target {
			prob += 1 - eps
		}
		if pol == nil {
			prob = 0.5
		}
		st, err := e.Step([]float64{float64(a)})
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, transition.Transition{State: obs, Action: []float64{float64(a)}, Reward: st.Reward, NextState: st.Observation, Done: true, Probability: prob})
	}
	return out
}

// The learned policy is evaluated offline on a held-out log collected by an
// ε-greedy version of it, so the propensities are known and the overlap is good.
// The off-policy estimate must agree with the policy's own average reward, measured
// by playing it on fresh contexts.
func TestOffPolicyEstimateAgreesWithTheTruth(t *testing.T) {
	if testing.Short() {
		t.Skip("trains and rolls out several policies")
	}
	ctx := context.Background()
	e := banditEnv(t)
	train := banditLog(t, e, nil, 0, 3000, 1)
	res, err := TrainDiscrete(ctx, train, 2, DiscreteConfig{Algorithm: CQL, TotalSteps: 5000, Seed: 1, Hidden: []int{32}})
	if err != nil {
		t.Fatal(err)
	}
	policy := func(x []float64) int { return int(res.Policy()(x)[0]) }

	held := banditLog(t, e, policy, 0.2, 4000, 2)

	rng := rand.New(rand.NewPCG(3, 3))
	var sum float64
	const rollouts = 20000
	for range rollouts {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		st, err := e.Step([]float64{float64(policy(obs))})
		if err != nil {
			t.Fatal(err)
		}
		sum += st.Reward
	}
	truth := sum / rollouts

	target := func(x []float64) []float64 {
		p := make([]float64, 2)
		p[policy(x)] = 1
		return p
	}
	model, err := ope.FitRewardModel(held, 2, 1e-3)
	if err != nil {
		t.Fatal(err)
	}
	dr, err := ope.DR(held, target, model, ope.Options{Bootstrap: 200, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	ips, err := ope.IPS(held, target, ope.Options{Bootstrap: 200, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("truth %.4f; IPS %.4f [%.4f, %.4f]; DR %.4f [%.4f, %.4f]", truth, ips.Value, ips.Low, ips.High, dr.Value, dr.Low, dr.High)
	if d := dr.Value - truth; d > 0.03 || d < -0.03 {
		t.Fatalf("DR estimate %.4f is more than 0.03 away from the truth %.4f", dr.Value, truth)
	}
}
