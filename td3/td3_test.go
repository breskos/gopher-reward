package td3

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
)

func TestConfigDefaultsAndChecks(t *testing.T) {
	c, err := Config{TotalSteps: 10}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.PolicyDelay != 2 || c.PolicyNoise != 0.2 || c.NoiseClip != 0.5 || c.critics() != 2 {
		t.Errorf("TD3 defaults = %+v", c)
	}
	d, err := Config{TotalSteps: 10, DDPG: true}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if d.PolicyDelay != 1 || d.PolicyNoise >= 0 || d.critics() != 1 {
		t.Errorf("DDPG preset = %+v, want one critic, a policy update every step and no smoothing", d)
	}
	bad := map[string]Config{
		"no steps":   {},
		"gamma high": {TotalSteps: 1, Gamma: 2},
		"tau high":   {TotalSteps: 1, Tau: 1.5},
		"batch big":  {TotalSteps: 1, BufferSize: 10, BatchSize: 64},
		"noise neg":  {TotalSteps: 1, ExplorationNoise: -1},
	}
	for name, cfg := range bad {
		if _, err := cfg.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestTrainRejectsDiscreteActions(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	if _, err := Train(context.Background(), e, Config{TotalSteps: 10}); err == nil {
		t.Fatal("a discrete action space was accepted")
	}
}

func TestTrainStopsOnCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	e, _ := envs.NewPendulum(nil)
	if _, err := Train(ctx, e, Config{TotalSteps: 100}); err == nil {
		t.Fatal("cancelled context did not stop the run")
	}
}

func TestTrainIsReproducible(t *testing.T) {
	cfg := Config{TotalSteps: 400, Warmup: 100, BatchSize: 32, Hidden: []int{8}, Seed: 7}
	e1, _ := envs.NewPendulum(nil)
	r1, err := Train(context.Background(), e1, cfg)
	if err != nil {
		t.Fatal(err)
	}
	e2, _ := envs.NewPendulum(nil)
	r2, err := Train(context.Background(), e2, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(r1.Returns) != len(r2.Returns) {
		t.Fatalf("%d and %d episodes", len(r1.Returns), len(r2.Returns))
	}
	for i := range r1.Returns {
		if r1.Returns[i] != r2.Returns[i] {
			t.Fatalf("episode %d: %v and %v", i, r1.Returns[i], r2.Returns[i])
		}
	}
}

func TestDeterministicStaysInBox(t *testing.T) {
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 300, Warmup: 100, BatchSize: 32, Hidden: []int{8}, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	act := Deterministic(res)
	for _, x := range [][]float64{{1, 0, 0}, {-1, 0, 8}, {0, 1, -8}} {
		a := act(x)
		if math.Abs(a[0]) > 2 {
			t.Fatalf("action %v outside [-2, 2]", a)
		}
	}
}

// TD3 swings the pendulum up: the deterministic policy keeps the rod up far better
// than random play (about −1200 per episode). It reaches about −150 with seed 1
// after 15,000 steps; the threshold is well below that.
func TestTD3SwingsUpPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 15000, Warmup: 1000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("TD3 mean return %.1f after %d steps", sum.MeanReturn, res.Steps)
	if sum.MeanReturn < -300 {
		t.Fatalf("mean return %.1f after %d steps, want at least -300", sum.MeanReturn, res.Steps)
	}
}

// DDPG on the same budget: the preset is a working algorithm of its own.
func TestDDPGSwingsUpPendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains for about a minute")
	}
	e, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 15000, Warmup: 1000, Seed: 1, DDPG: true})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), e, Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("DDPG mean return %.1f after %d steps", sum.MeanReturn, res.Steps)
	if sum.MeanReturn < -400 {
		t.Fatalf("mean return %.1f after %d steps, want at least -400", sum.MeanReturn, res.Steps)
	}
}
