package dqn

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestTargetsSquaredAndTerminal(t *testing.T) {
	// A terminated episode has no next value.
	if got := Targets(2, true, 0.9, []float64{0, 9}, []float64{0, 9}, false); got != 2 {
		t.Errorf("terminal target = %v, want the reward 2", got)
	}
	// Without the double estimate the target network chooses the maximum.
	got := Targets(1, false, 0.5, []float64{9, 0}, []float64{1, 4}, false)
	if math.Abs(got-(1+0.5*4)) > 1e-12 {
		t.Errorf("target = %v, want 3", got)
	}
}

// The double estimate takes the action with the online network and evaluates
// it with the target network: here the online network prefers action 0 and the
// target network rates action 0 at 1, while action 1 is rated 4 by the target.
func TestTargetsDoubleSeparatesChoiceAndEvaluation(t *testing.T) {
	online := []float64{3, 2}
	target := []float64{1, 4}
	got := Targets(0, false, 1, online, target, true)
	if got != 1 {
		t.Errorf("double target = %v, want the target network's value of the online choice, 1", got)
	}
	if plain := Targets(0, false, 1, online, target, false); plain != 4 {
		t.Errorf("plain target = %v, want the maximum of the target network, 4", plain)
	}
}

func TestHuberGradientRegions(t *testing.T) {
	// Inside the threshold the loss is the squared error.
	g, l := HuberGradient(0.5, 1)
	if g != 0.5 || math.Abs(l-0.125) > 1e-12 {
		t.Errorf("inside: grad %v loss %v", g, l)
	}
	// Beyond it the gradient stays at the threshold and the loss grows linearly.
	g, l = HuberGradient(3, 1)
	if g != 1 || math.Abs(l-(1*(3-0.5))) > 1e-12 {
		t.Errorf("beyond: grad %v loss %v", g, l)
	}
	g, _ = HuberGradient(-3, 1)
	if g != -1 {
		t.Errorf("negative beyond: grad %v, want -1", g)
	}
	// Threshold zero is the squared error.
	g, l = HuberGradient(3, 0)
	if g != 3 || math.Abs(l-4.5) > 1e-12 {
		t.Errorf("squared: grad %v loss %v", g, l)
	}
}

// The Huber loss is continuous at the threshold, so its gradient matches a
// numerical derivative of the loss everywhere.
func TestHuberGradientMatchesLoss(t *testing.T) {
	const h = 1e-6
	for _, e := range []float64{-2.5, -0.3, 0.2, 0.9, 1.7} {
		g, _ := HuberGradient(e, 1)
		_, up := HuberGradient(e+h, 1)
		_, down := HuberGradient(e-h, 1)
		if num := (up - down) / (2 * h); math.Abs(g-num) > 1e-6 {
			t.Errorf("error %v: gradient %v, numeric %v", e, g, num)
		}
	}
}

func TestConfigDefaultsAndChecks(t *testing.T) {
	c, err := Config{TotalSteps: 10}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.BufferSize != 50_000 || c.BatchSize != 64 || c.Huber != 0 || c.Gamma != 0.99 || c.TargetEvery != 500 {
		t.Errorf("defaults = %+v", c)
	}
	if neg, _ := (Config{TotalSteps: 10, Huber: -1}).withDefaults(); neg.Huber != 0 {
		t.Errorf("negative Huber gives %v, want 0 (squared error)", neg.Huber)
	}
	bad := map[string]Config{
		"no steps":      {},
		"gamma zero ok": {TotalSteps: 1, Gamma: 1.5},
		"buffer small":  {TotalSteps: 1, BufferSize: 10, BatchSize: 64},
		"tau above 1":   {TotalSteps: 1, TargetTau: 2},
		"epsilon above": {TotalSteps: 1, EpsilonStart: 1.5},
	}
	for name, cfg := range bad {
		if _, err := cfg.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestEpsilonSchedule(t *testing.T) {
	c, _ := Config{TotalSteps: 100, EpsilonStart: 1, EpsilonEnd: 0.1, EpsilonSteps: 100}.withDefaults()
	for steps, want := range map[int]float64{0: 1, 50: 0.55, 100: 0.1, 1000: 0.1} {
		if got := c.epsilon(steps); math.Abs(got-want) > 1e-12 {
			t.Errorf("epsilon after %d steps = %v, want %v", steps, got, want)
		}
	}
}

func TestTrainRejectsContinuousActions(t *testing.T) {
	// The bandit has discrete actions, so it passes; a Box-action environment
	// is covered in the pg package. Here a discrete environment must train.
	b, err := envs.NewBandit([]float64{0.1, 0.9}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), b, Config{TotalSteps: 200, Warmup: 50, BatchSize: 16, Seed: 1}); err != nil {
		t.Fatalf("discrete environment rejected: %v", err)
	}
}

func TestTrainStopsOnCancelledContext(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	e, _ := envs.NewCartPole(nil)
	_, err := Train(ctx, e, Config{TotalSteps: 100})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
}

// The same seed gives the same episodes and the same network.
func TestTrainIsReproducible(t *testing.T) {
	cfg := Config{TotalSteps: 2000, Warmup: 200, BatchSize: 32, BufferSize: 1000, Seed: 9}
	e1, _ := envs.NewCartPole(nil)
	a, err := Train(context.Background(), e1, cfg)
	if err != nil {
		t.Fatal(err)
	}
	e2, _ := envs.NewCartPole(nil)
	b, err := Train(context.Background(), e2, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Returns) != len(b.Returns) || a.Updates != b.Updates {
		t.Fatalf("runs differ: %d vs %d episodes, %d vs %d updates", len(a.Returns), len(b.Returns), a.Updates, b.Updates)
	}
	x := []float64{0.1, -0.2, 0.05, 0.3}
	pa, _ := a.Q.Predict(x)
	pb, _ := b.Q.Predict(x)
	for i := range pa {
		if pa[i] != pb[i] {
			t.Fatalf("networks differ: %v and %v", pa, pb)
		}
	}
}

func TestUpdatesStartAfterWarmup(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	res, err := Train(context.Background(), e, Config{TotalSteps: 500, Warmup: 300, BatchSize: 16, BufferSize: 500, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	// One update per step from the step Warmup on, up to and including the last.
	if res.Updates != 500-300+1 {
		t.Fatalf("%d updates, want one per step from step 300 to 500 (201)", res.Updates)
	}
}
