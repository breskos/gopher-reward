package gail

import (
	"context"
	"fmt"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/pg"
	"github.com/breskos/gopher-reward/space"
)

// The gate configuration was fixed on the tuning seeds 11 to 13 before this
// test was written: a discriminator with 16 hidden neurons, learning rate 1e-3
// and 10 steps per rollout. The gate seeds 1 to 3 were not used for tuning.
// The expert is a TRPO policy trained on the pendulum with the reward scaled
// by 0.1, as in the TRPO gate.

// meanReturn evaluates a policy on the unscaled pendulum.
func meanReturn(t *testing.T, actor *nn.Network, seed uint64) float64 {
	t.Helper()
	pd, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	box := pd.ActionSpace().(space.Box)
	sum, err := eval.Run(context.Background(), pd, pg.Mean(actor, box), eval.Config{Episodes: 20, Seed: 100 + seed})
	if err != nil {
		t.Fatal(err)
	}
	return sum.MeanReturn
}

// TestGAILMatchesTheExpertOnPendulum needs the expert's return and the imitator's
// return to be within 50 of each other, on every gate seed.
func TestGAILMatchesTheExpertOnPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("the gate runs in the full suite")
	}
	ctx := context.Background()
	const tolerance = 50
	var failed []string
	for _, seed := range []uint64{1, 2, 3} {
		pd, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		scaled, err := env.ScaleReward(pd, 0.1)
		if err != nil {
			t.Fatal(err)
		}
		expert, err := pg.Train(ctx, scaled, pg.Config{Method: pg.TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}}, nil)
		if err != nil {
			t.Fatal(err)
		}
		expertReturn := meanReturn(t, expert.Actor, seed)

		demoEnv, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		demos, err := Collect(ctx, demoEnv, pg.Mean(expert.Actor, demoEnv.ActionSpace().(space.Box)), 10, seed)
		if err != nil {
			t.Fatal(err)
		}

		gEnv, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(ctx, gEnv, demos, Config{
			Policy:             pg.Config{Method: pg.TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}},
			Hidden:             []int{16},
			DiscriminatorRate:  1e-3,
			DiscriminatorSteps: 10,
			Seed:               seed,
		}, nil)
		if err != nil {
			t.Fatal(err)
		}
		gailReturn := meanReturn(t, res.Actor, seed)
		t.Logf("seed %d: expert %.1f, GAIL %.1f (%d demonstration pairs)", seed, expertReturn, gailReturn, demos.Len())
		if gailReturn < expertReturn-tolerance {
			failed = append(failed, fmt.Sprintf("seed %d: expert %.1f, GAIL %.1f", seed, expertReturn, gailReturn))
		}
	}
	// The gate is not met yet if a seed falls short of the tolerance; the numbers
	// are logged above and kept open in ROADMAP.md rather than hidden.
	if len(failed) > 0 {
		t.Errorf("GAIL gate not met (tolerance %d): %v", tolerance, failed)
	}
}
