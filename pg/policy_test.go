package pg

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// Result.Policy picks the right policy for the action space of the run.
func TestResultPolicyMatchesTheSpace(t *testing.T) {
	never1 := func([]float64) []bool { return []bool{true, false} }
	cases := map[string]struct {
		mk   func() (env.Env, error)
		cfg  func(Config) Config
		want func(r *Result, e env.Env) eval.Policy
	}{
		"discrete": {
			mk:   func() (env.Env, error) { return envs.NewCartPole(nil) },
			want: func(r *Result, _ env.Env) eval.Policy { return Greedy(r.Actor) },
		},
		"masked": {
			mk:   func() (env.Env, error) { return envs.NewCartPole(nil) },
			cfg:  func(c Config) Config { c.ActionMask = never1; return c },
			want: func(r *Result, _ env.Env) eval.Policy { return MaskedGreedy(r.Actor, never1) },
		},
		"box": {
			mk:   func() (env.Env, error) { return envs.NewPendulum(nil) },
			want: func(r *Result, e env.Env) eval.Policy { return Mean(r.Actor, e.ActionSpace().(space.Box)) },
		},
		"gsde": {
			mk:   func() (env.Env, error) { return envs.NewPendulum(nil) },
			cfg:  func(c Config) Config { c.GSDE = true; return c },
			want: func(r *Result, e env.Env) eval.Policy { return Mean(r.Actor, e.ActionSpace().(space.Box)) },
		},
		"multi-discrete": {
			mk: func() (env.Env, error) { return envs.NewDials() },
			want: func(r *Result, e env.Env) eval.Policy {
				return MultiGreedy(r.Actor, e.ActionSpace().(space.MultiDiscrete).Sizes())
			},
		},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			e, err := c.mk()
			if err != nil {
				t.Fatal(err)
			}
			cfg := Config{Method: PPO, TotalSteps: 256, Rollout: 128, Seed: 1}
			if c.cfg != nil {
				cfg = c.cfg(cfg)
			}
			res, err := Train(context.Background(), e, cfg, nil)
			if err != nil {
				t.Fatal(err)
			}
			got, want := res.Policy(), c.want(res, e)
			obs, err := e.Reset(rand.New(rand.NewPCG(1, 1)))
			if err != nil {
				t.Fatal(err)
			}
			for range 20 {
				a, b := got(obs), want(obs)
				if !slices.Equal(a, b) {
					t.Fatalf("Policy gives %v, want %v", a, b)
				}
				st, err := e.Step(a)
				if err != nil {
					t.Fatal(err)
				}
				if st.Done() {
					break
				}
				obs = st.Observation
			}
			if name == "masked" {
				if a := got(obs); a[0] != 0 {
					t.Fatalf("the masked policy chose %v, the mask allows only 0", a)
				}
			}
		})
	}
}
