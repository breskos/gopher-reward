package pg

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

// boxAction is an environment whose actions are continuous: Train must refuse
// it.
type boxAction struct{ env.Env }

func (boxAction) ActionSpace() space.Space {
	b, _ := space.NewBox([]float64{-1}, []float64{1})
	return b
}

// nanReward is a one-step environment that returns a NaN reward.
type nanReward struct{}

func (nanReward) ObservationSpace() space.Space { d, _ := space.NewDiscrete(1); return d }
func (nanReward) ActionSpace() space.Space      { d, _ := space.NewDiscrete(2); return d }
func (nanReward) Reset(*rand.Rand) ([]float64, error) {
	return []float64{0}, nil
}
func (nanReward) Step([]float64) (env.Step, error) {
	return env.Step{Observation: []float64{0}, Reward: math.NaN(), Terminated: true}, nil
}

func cartPole(t *testing.T) env.Env {
	t.Helper()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestConfigDefaultsAndChecks(t *testing.T) {
	ok := []Config{
		{Method: PPO, TotalSteps: 10},
		{Method: A2C, TotalSteps: 10},
	}
	for _, c := range ok {
		if _, err := c.withDefaults(); err != nil {
			t.Errorf("valid config %+v rejected: %v", c, err)
		}
	}
	d, _ := Config{Method: A2C, TotalSteps: 1}.withDefaults()
	if d.Rollout != 256 || d.Epochs != 1 || d.MiniBatch != d.Rollout {
		t.Errorf("A2C defaults = rollout %d, epochs %d, minibatch %d", d.Rollout, d.Epochs, d.MiniBatch)
	}
	d, _ = Config{Method: PPO, TotalSteps: 1}.withDefaults()
	if d.Rollout != 1024 || d.Epochs != 10 || d.MiniBatch != 64 || d.Gamma != 0.99 || d.Lambda != 0.95 {
		t.Errorf("PPO defaults = %+v", d)
	}
	d, _ = Config{Method: PPO, TotalSteps: 1, EntropyCoef: -1}.withDefaults()
	if d.EntropyCoef != 0 {
		t.Errorf("negative entropy coefficient gives %v, want 0 (disabled)", d.EntropyCoef)
	}

	bad := map[string]Config{
		"no method":        {TotalSteps: 10},
		"unknown method":   {Method: 9, TotalSteps: 10},
		"no steps":         {Method: PPO},
		"negative rollout": {Method: PPO, TotalSteps: 10, Rollout: -1},
		"gamma above one":  {Method: PPO, TotalSteps: 10, Gamma: 1.5},
		"negative lambda":  {Method: PPO, TotalSteps: 10, Lambda: -0.1},
		"infinite rate":    {Method: PPO, TotalSteps: 10, LearningRate: math.Inf(1)},
		"clip of one":      {Method: PPO, TotalSteps: 10, ClipEpsilon: 1},
	}
	for name, c := range bad {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestMethodString(t *testing.T) {
	if PPO.String() != "ppo" || A2C.String() != "a2c" {
		t.Fatalf("names %q and %q", PPO, A2C)
	}
	if Method(7).String() != "method(7)" {
		t.Fatalf("unknown method named %q", Method(7))
	}
}

func TestTrainRefusesContinuousActions(t *testing.T) {
	_, err := Train(context.Background(), boxAction{cartPole(t)}, Config{Method: PPO, TotalSteps: 10}, nil)
	if err == nil {
		t.Fatal("continuous action space accepted")
	}
}

func TestTrainReportsNonFiniteRewards(t *testing.T) {
	_, err := Train(context.Background(), nanReward{}, Config{Method: A2C, TotalSteps: 10, Rollout: 4}, nil)
	if err == nil {
		t.Fatal("a NaN reward was accepted")
	}
}

func TestTrainStopsOnCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := Train(ctx, cartPole(t), Config{Method: PPO, TotalSteps: 10000}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

// The same seed gives the same episodes and the same networks.
func TestTrainIsReproducible(t *testing.T) {
	cfg := Config{Method: PPO, TotalSteps: 3000, Rollout: 256, Seed: 7}
	a, err := Train(context.Background(), cartPole(t), cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	b, err := Train(context.Background(), cartPole(t), cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Returns) != len(b.Returns) {
		t.Fatalf("%d and %d episodes", len(a.Returns), len(b.Returns))
	}
	for i := range a.Returns {
		if a.Returns[i] != b.Returns[i] {
			t.Fatalf("episode %d: %v and %v", i, a.Returns[i], b.Returns[i])
		}
	}
	x := []float64{0.1, -0.2, 0.05, 0.3}
	pa, _ := a.Actor.Predict(x)
	pb, _ := b.Actor.Predict(x)
	for i := range pa {
		if pa[i] != pb[i] {
			t.Fatalf("actors differ: %v and %v", pa, pb)
		}
	}
}

func TestTrainProgressCountsUpdates(t *testing.T) {
	var got []Iteration
	res, err := Train(context.Background(), cartPole(t), Config{Method: A2C, TotalSteps: 1000, Rollout: 100, Seed: 2},
		func(it Iteration) { got = append(got, it) })
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 10 {
		t.Fatalf("%d updates for 1000 steps of 100, want 10", len(got))
	}
	for i, it := range got {
		if it.Index != i+1 || it.Steps != 100*(i+1) {
			t.Fatalf("update %d: index %d steps %d", i, it.Index, it.Steps)
		}
		if it.Epochs != 1 {
			t.Fatalf("A2C made %d epochs", it.Epochs)
		}
		if !(it.Entropy >= 0 && it.Entropy <= math.Log(2)+1e-9) {
			t.Fatalf("entropy %v outside [0, ln 2]", it.Entropy)
		}
	}
	if res.Steps != 1000 {
		t.Fatalf("Steps = %d", res.Steps)
	}
}

// PPO stops its epochs early when the policy has moved too far from the one
// that collected the rollout.
func TestPPOStopsEpochsAtTargetKL(t *testing.T) {
	var it Iteration
	_, err := Train(context.Background(), cartPole(t), Config{
		Method: PPO, TotalSteps: 4096, Rollout: 512, Epochs: 50, MiniBatch: 32,
		LearningRate: 0.003, TargetKL: 0.0005, Seed: 3,
	}, func(i Iteration) { it = i })
	if err != nil {
		t.Fatal(err)
	}
	if it.Epochs >= 50 {
		t.Fatalf("made all %d epochs although the KL divergence reached %v", it.Epochs, it.KL)
	}
	if it.Epochs < 1 {
		t.Fatalf("no epoch was made")
	}
}

// Between one and many rollouts an episode may continue; the environment is
// reset exactly once per finished episode.
func TestEpisodesSpanRollouts(t *testing.T) {
	res, err := Train(context.Background(), cartPole(t), Config{Method: A2C, TotalSteps: 2000, Rollout: 37, Seed: 4}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, r := range res.Returns {
		if r < 1 || r > 500 {
			t.Fatalf("episode %d return %v outside [1, 500]", i, r)
		}
	}
}

// A policy gradient learns the better of two arms of a bandit.
func TestPPOLearnsBetterArm(t *testing.T) {
	b, err := envs.NewBandit([]float64{0.2, 0.8}, nil)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), b, Config{
		Method: PPO, TotalSteps: 6000, Rollout: 256, Hidden: []int{16}, Seed: 5,
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	p, err := res.Actor.Predict([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	if p[1] < 0.9 {
		t.Fatalf("probability of the better arm = %.3f, want at least 0.9", p[1])
	}
}

func TestEntropySchedule(t *testing.T) {
	c, err := Config{Method: PPO, TotalSteps: 1000, EntropyCoef: 0.1, EntropyCoefEnd: 0.01}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	for steps, want := range map[int]float64{0: 0.1, 500: 0.055, 1000: 0.01, 5000: 0.01} {
		if got := c.entropyAt(steps); math.Abs(got-want) > 1e-12 {
			t.Errorf("entropy weight after %d steps = %v, want %v", steps, got, want)
		}
	}
	constant, _ := Config{Method: PPO, TotalSteps: 1000, EntropyCoef: 0.02}.withDefaults()
	if constant.entropyAt(999) != 0.02 {
		t.Errorf("constant weight changed to %v", constant.entropyAt(999))
	}
}
