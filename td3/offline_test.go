package td3

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// pendulumLog plays the policy with Gaussian noise of the given standard deviation
// (in action units) and returns every transition.
func pendulumLog(t *testing.T, e env.Env, pol func([]float64) []float64, noise float64, episodes int, seed uint64) []transition.Transition {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 5))
	var out []transition.Transition
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		for {
			a := pol(obs)
			for j := range a {
				a[j] = min(max(a[j]+noise*rng.NormFloat64(), -2), 2) // the pendulum's box
			}
			st, err := e.Step(a)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, transition.Transition{State: obs, Action: a, Reward: st.Reward, NextState: st.Observation, Done: st.Terminated, Probability: 1})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return out
}

func TestOfflineRejectsMismatchedLogs(t *testing.T) {
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	if _, err := TrainOffline(context.Background(), nil, box, Config{TotalSteps: 10}); err == nil {
		t.Fatal("empty log accepted")
	}
	bad := []transition.Transition{{State: []float64{0, 0}, Action: []float64{0, 0}, NextState: []float64{0, 0}}}
	if _, err := TrainOffline(context.Background(), bad, box, Config{TotalSteps: 10}); err == nil {
		t.Fatal("log with two action values accepted for a one-dimensional box")
	}
	if _, err := (Config{TotalSteps: 10, ConservativeWeight: -1}).withDefaults(); err == nil {
		t.Fatal("negative conservative weight accepted")
	}
}

// Offline TD3+BC, and TD3+BC with the conservative critic, learn the pendulum from
// a log of a noisy good policy, without touching the environment during learning.
// Random play scores about −1200; the online TD3 policy that made the log scores
// about −180. The offline policies are required to keep the rod up (at least −400).
// The conservative penalty alone does not do this: without the imitation term the
// policy leaves the log (about −1200 to −800 for weights 0.1 to 5 in our runs).
func TestOfflineLearnersSwingUpPendulumFromALog(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	e, _ := envs.NewPendulum(nil)
	online, err := Train(context.Background(), e, Config{TotalSteps: 15000, Warmup: 1000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	data := pendulumLog(t, e, Deterministic(online), 0.3, 40, 7)
	t.Logf("log: %d transitions", len(data))
	box, _ := space.NewBox([]float64{-2}, []float64{2})
	cases := map[string]Config{
		"td3+bc":          {TotalSteps: 20000, BehaviourWeight: 2.5, Seed: 2},
		"conservative+bc": {TotalSteps: 20000, ConservativeWeight: 1, BehaviourWeight: 2.5, Seed: 2},
	}
	for name, cfg := range cases {
		res, err := TrainOffline(context.Background(), data, box, cfg)
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: mean return %.1f after %d gradient steps, no environment steps", name, sum.MeanReturn, res.Updates)
		if sum.MeanReturn < -400 {
			t.Fatalf("%s reaches %.1f, want at least -400", name, sum.MeanReturn)
		}
	}
}
