package dqn

import (
	"context"
	"fmt"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

func cartPole() env.Env {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		panic(err)
	}
	return e
}

// Without KeepBest the network from the end of training is returned; with it,
// the best check. A checkpoint that scored higher than the last one is kept.
func TestKeepBestReturnsBestCheckpoint(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for several seconds")
	}
	cfg := Config{
		TotalSteps: 20_000, Double: true, TargetTau: 0.01, Seed: 3,
		KeepBest: true, CheckEvery: 2_000, CheckEpisodes: 5, CheckEnv: cartPole,
	}
	res, err := Train(context.Background(), cartPole(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.BestStep == 0 || res.BestStep%2_000 != 0 {
		t.Fatalf("best step %d is not a check step", res.BestStep)
	}
	if res.BestScore <= 0 {
		t.Fatalf("best score %v", res.BestScore)
	}
	// Scoring the returned network again on the same check episodes gives the best score.
	sum, err := eval.Run(context.Background(), cartPole(), Greedy(res.Q), eval.Config{Episodes: 5, Seed: 5001})
	if err != nil {
		t.Fatal(err)
	}
	if sum.MeanReturn != res.BestScore {
		t.Fatalf("returned network scores %v on the check episodes, the best check was %v", sum.MeanReturn, res.BestScore)
	}
}

func TestKeepBestNeedsCheckEnv(t *testing.T) {
	_, err := Train(context.Background(), cartPole(), Config{TotalSteps: 10, KeepBest: true})
	if err == nil {
		t.Fatal("KeepBest without CheckEnv accepted")
	}
}

// Regression for the collapse after the maximum: with KeepBest these seeds
// reached the maximum, and each must stay above 200 (random play is about 22).
func TestKeepBestAvoidsCollapse(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute and a half")
	}
	for _, seed := range []uint64{61, 62} {
		t.Run(fmt.Sprint("seed", seed), func(t *testing.T) {
			t.Parallel()
			res, err := Train(context.Background(), cartPole(), Config{
				TotalSteps: 80_000, Double: true, TargetTau: 0.01, LearningRate: 1e-3, Seed: seed,
				KeepBest: true, CheckEnv: cartPole,
			})
			if err != nil {
				t.Fatal(err)
			}
			sum, err := eval.Run(context.Background(), cartPole(), Greedy(res.Q), eval.Config{Episodes: 20, Seed: 1001})
			if err != nil {
				t.Fatal(err)
			}
			if sum.MeanReturn < 200 {
				t.Errorf("greedy policy reaches %.1f, want at least 200", sum.MeanReturn)
			}
		})
	}
}
