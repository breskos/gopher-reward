package gail

import (
	"context"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/space"
)

// The gate of GAIL, version 2, declared before the run under method 2 of
// docs/gates.md. The configuration is that of version 1, fixed on the tuning
// seeds 11 to 13: a discriminator with 16 hidden neurons, learning rate 1e-3 and
// 10 steps per rollout; the policy is TRPO with rollouts of 2048, hidden 64 and
// 64, 200,000 steps. The expert is a TRPO policy trained on the pendulum with
// the reward scaled by 0.1, as in the TRPO gate, and gives 10 demonstration
// episodes. The score of a seed is the imitator's return minus the expert's,
// both with the mean action over 50 episodes of the unscaled pendulum with the
// evaluation seed 1001. Passes when the IQM is at least −50 and at least 70 % of
// the ten confirmation seeds reach −50.
//
// Version 1 asked for −50 on each of the seeds 1 to 3 and was met; the tuning
// seed 15 failed under every setting tried (docs/gail.md).
//
// Version 3, declared before its run: the setting and the threshold of
// version 2, on the seeds 111 to 120, after the fix that keeps one Adam
// optimizer for the discriminator. Version 2 was not met (IQM −66.4): the
// discriminator made a new optimizer for every step, so every step was a
// step of the learning rate times the sign of the gradient. On the
// development seeds 11 to 16 and 21 to 26 the fix took the seeds within 50 of
// the expert from 8 to 10 of 12. The setting is now the default.
const gailTolerance = 50

// meanReturn evaluates a policy on the unscaled pendulum.
func meanReturn(actor *nn.Network) (float64, error) {
	pd, err := envs.NewPendulum(nil)
	if err != nil {
		return 0, err
	}
	box := pd.ActionSpace().(space.Box)
	sum, err := eval.Run(context.Background(), pd, pg.Mean(actor, box), eval.Config{Episodes: 50, Seed: 1001})
	if err != nil {
		return 0, err
	}
	return sum.MeanReturn, nil
}

func TestGAILMatchesTheExpertOnPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	ctx := context.Background()
	policy := func(seed uint64) pg.Config {
		return pg.Config{Method: pg.TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}}
	}
	gaps, err := gate.Run(gate.NextSeeds, func(seed uint64) (float64, error) {
		pd, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		scaled, err := env.ScaleReward(pd, 0.1)
		if err != nil {
			return 0, err
		}
		expert, err := pg.Train(ctx, scaled, policy(seed), nil)
		if err != nil {
			return 0, err
		}
		expertReturn, err := meanReturn(expert.Actor)
		if err != nil {
			return 0, err
		}
		demoEnv, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		demos, err := Collect(ctx, demoEnv, pg.Mean(expert.Actor, demoEnv.ActionSpace().(space.Box)), 10, seed)
		if err != nil {
			return 0, err
		}
		gEnv, err := envs.NewPendulum(nil)
		if err != nil {
			return 0, err
		}
		res, err := Train(ctx, gEnv, demos, Config{Policy: policy(seed), Seed: seed}, nil)
		if err != nil {
			return 0, err
		}
		gailReturn, err := meanReturn(res.Actor)
		if err != nil {
			return 0, err
		}
		t.Logf("seed %d: expert %.1f, GAIL %.1f", seed, expertReturn, gailReturn)
		return gailReturn - expertReturn, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.NextSeeds, gaps, gate.Criterion{Name: "GAIL return minus the expert's on the pendulum", Threshold: -gailTolerance})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
