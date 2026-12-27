package offline

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/td3"
	"github.com/breskos/gopher-reward/transition"
)

// noisyPendulumLog plays pol with Gaussian noise, clipped to the pendulum's box.
func noisyPendulumLog(t *testing.T, pol func([]float64) []float64, noise float64, episodes int, seed uint64) []transition.Transition {
	t.Helper()
	e, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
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
				a[j] = min(max(a[j]+noise*rng.NormFloat64(), -2), 2)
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

// The continuous IQL learns the pendulum from a log of a noisy online TD3 policy,
// without environment steps during learning. The rod must be kept up (at least −400).
func TestContinuousIQLSwingsUpPendulumFromALog(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	ctx := context.Background()
	e, _ := envs.NewPendulum(nil)
	online, err := td3.Train(ctx, e, td3.Config{TotalSteps: 15000, Warmup: 1000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	data := noisyPendulumLog(t, td3.Deterministic(online), 0.3, 40, 7)
	box, _ := space.NewBox([]float64{-2}, []float64{2})
	res, err := TrainContinuousIQL(ctx, data, box, ContinuousConfig{TotalSteps: 30000, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(ctx, e, func(o []float64) []float64 { return res.Policy(o) }, eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("iql: mean return %.1f after %d gradient steps", sum.MeanReturn, res.Steps)
	if sum.MeanReturn < -400 {
		t.Fatalf("continuous IQL reaches %.1f, want at least -400", sum.MeanReturn)
	}
}

func TestContinuousIQLRejectsBadConfig(t *testing.T) {
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	if _, err := TrainContinuousIQL(context.Background(), nil, box, ContinuousConfig{}); err == nil {
		t.Fatal("empty log accepted")
	}
	if _, err := (ContinuousConfig{Expectile: 0.3}).withDefaults(); err == nil {
		t.Fatal("expectile below one half accepted")
	}
}
