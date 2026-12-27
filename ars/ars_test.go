package ars

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

var (
	errReset = errors.New("reset failed")
	errStep  = errors.New("step failed")
)

// faultEnv wraps an environment and fails its reset, or its step after failAt steps.
type faultEnv struct {
	env.Env
	resetFails bool
	shortObs   bool
	failAt     int
	steps      int
}

func (f *faultEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if f.resetFails {
		return nil, errReset
	}
	if f.shortObs {
		return []float64{0}, nil
	}
	return f.Env.Reset(rng)
}

func (f *faultEnv) Step(a []float64) (env.Step, error) {
	f.steps++
	if f.failAt > 0 && f.steps >= f.failAt {
		return env.Step{}, errStep
	}
	return f.Env.Step(a)
}

// otherActions reports an action space that is neither discrete nor a Box.
type otherActions struct{ env.Env }

type fakeSpace struct{ space.Space }

func (otherActions) ActionSpace() space.Space { return fakeSpace{} }

func pendulums(t *testing.T, n int) []env.Env {
	t.Helper()
	out := make([]env.Env, n)
	for i := range out {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = p
	}
	return out
}

func cartPoles(t *testing.T, n int) []env.Env {
	t.Helper()
	out := make([]env.Env, n)
	for i := range out {
		c, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		out[i] = c
	}
	return out
}

func TestConfigDefaultsAndValidation(t *testing.T) {
	cfg, err := Config{}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Directions != 16 || cfg.Top != 8 || cfg.StepSize != 0.02 || cfg.Noise != 0.03 ||
		cfg.Iterations != 100 || cfg.MaxEpisodeSteps != 1000 {
		t.Fatalf("defaults %+v", cfg)
	}

	bad := map[string]Config{
		"Directions":      {Directions: -1},
		"Top zero":        {Directions: 4, Top: -1},
		"Top above":       {Directions: 4, Top: 5},
		"StepSize zero":   {StepSize: -1},
		"StepSize inf":    {StepSize: math.Inf(1)},
		"StepSize nan":    {StepSize: math.NaN()},
		"Noise negative":  {Noise: -1},
		"Noise inf":       {Noise: math.Inf(1)},
		"Iterations":      {Iterations: -1},
		"MaxEpisodeSteps": {MaxEpisodeSteps: -1},
	}
	for name, c := range bad {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted %+v", name, c)
		}
	}
}

func TestTrainRejectsBadInput(t *testing.T) {
	ctx := context.Background()
	if _, err := Train(ctx, nil, Config{}, nil); err == nil {
		t.Error("no environment: accepted")
	}
	if _, err := Train(ctx, pendulums(t, 1), Config{StepSize: -1}, nil); err == nil {
		t.Error("bad configuration: accepted")
	}
	odd := []env.Env{otherActions{pendulums(t, 1)[0]}}
	if _, err := Train(ctx, odd, Config{Iterations: 1}, nil); err == nil {
		t.Error("an action space that is neither discrete nor a Box: accepted")
	}
	if _, err := Train(ctx, pendulums(t, 1), Config{Iterations: 1, Hidden: []int{0}}, nil); err == nil {
		t.Error("an empty hidden layer: accepted")
	}
}

func TestTrainReportsEnvironmentFailures(t *testing.T) {
	cfg := Config{Iterations: 2, Directions: 2, Top: 1, MaxEpisodeSteps: 10, Seed: 1}
	reset := []env.Env{&faultEnv{Env: pendulums(t, 1)[0], resetFails: true}}
	if _, err := Train(context.Background(), reset, cfg, nil); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v, want %v", err, errReset)
	}

	// An observation of the wrong size is a broken environment; the policy rejects it.
	short := []env.Env{&faultEnv{Env: pendulums(t, 1)[0], shortObs: true}}
	if _, err := Train(context.Background(), short, cfg, nil); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("short observation: error %v, want %v", err, nn.ErrDimension)
	}

	// The second worker fails, so the error comes from a goroutine that is not the first.
	step := []env.Env{pendulums(t, 1)[0], &faultEnv{Env: pendulums(t, 1)[0], failAt: 3}}
	if _, err := Train(context.Background(), step, cfg, nil); !errors.Is(err, errStep) {
		t.Errorf("step: error %v, want %v", err, errStep)
	}
}

func TestTrainStopsOnCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	res, err := Train(ctx, pendulums(t, 1), Config{Iterations: 5, Seed: 1}, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error %v, want %v", err, context.Canceled)
	}
	if res == nil || res.Steps != 0 {
		t.Fatalf("result %+v, want the untrained policy with no steps", res)
	}
}

// The result does not depend on how many workers evaluate the candidates.
func TestTrainIsReproducibleAcrossWorkerCounts(t *testing.T) {
	cfg := Config{Iterations: 3, Directions: 4, Top: 2, Hidden: []int{4}, MaxEpisodeSteps: 20, Seed: 7}
	one, err := Train(context.Background(), pendulums(t, 1), cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	three, err := Train(context.Background(), pendulums(t, 3), cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	a, b := params(one.Actor), params(three.Actor)
	for j := range a {
		if a[j] != b[j] {
			t.Fatalf("parameter %d differs: %g and %g", j, a[j], b[j])
		}
	}
	if one.Steps != three.Steps || one.Steps != 3*2*4*20 {
		t.Fatalf("steps %d and %d, want %d", one.Steps, three.Steps, 3*2*4*20)
	}
	for j := range one.Mean {
		if one.Mean[j] != three.Mean[j] || one.Std[j] != three.Std[j] {
			t.Fatalf("normalization %d differs", j)
		}
	}
}

func TestProgressReportsEachIteration(t *testing.T) {
	cfg := Config{Iterations: 4, Directions: 2, Top: 1, MaxEpisodeSteps: 5, Seed: 2}
	var got []Iteration
	if _, err := Train(context.Background(), pendulums(t, 2), cfg, func(it Iteration) {
		got = append(got, it)
	}); err != nil {
		t.Fatal(err)
	}
	if len(got) != cfg.Iterations {
		t.Fatalf("%d reports, want %d", len(got), cfg.Iterations)
	}
	for i, it := range got {
		if it.Index != i+1 || it.Steps != (i+1)*4*5 {
			t.Errorf("report %d: %+v", i, it)
		}
		if math.IsNaN(it.MeanReturn) {
			t.Errorf("report %d: mean return is NaN", i)
		}
	}
}

// MaxEpisodeSteps cuts an episode that the environment does not end.
func TestMaxEpisodeStepsCutsTheEpisode(t *testing.T) {
	cfg := Config{Iterations: 2, Directions: 2, Top: 1, MaxEpisodeSteps: 5, Seed: 3}
	res, err := Train(context.Background(), pendulums(t, 1), cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if want := 2 * 4 * 5; res.Steps != want {
		t.Fatalf("steps %d, want %d", res.Steps, want)
	}
}

func TestTrainOnDiscreteAndBoxActions(t *testing.T) {
	ctx := context.Background()
	cart, err := Train(ctx, cartPoles(t, 2), Config{Iterations: 3, Directions: 4, Top: 2, Seed: 4}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !cart.discrete {
		t.Error("CartPole's discrete actions are not recognized")
	}
	if a := cart.Policy()(make([]float64, 4)); len(a) != 1 || (a[0] != 0 && a[0] != 1) {
		t.Errorf("discrete action %v, want index 0 or 1", a)
	}

	pend, err := Train(ctx, pendulums(t, 2), Config{Iterations: 3, Directions: 4, Top: 2, Hidden: []int{4}, Seed: 4}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if pend.discrete {
		t.Error("the pendulum's Box is taken for discrete")
	}
	for _, obs := range [][]float64{{1, 0, 0}, {-1, 0, 5}} {
		a := pend.Policy()(obs)
		if len(a) != 1 || a[0] < -2 || a[0] > 2 {
			t.Errorf("box action %v for %v is outside the bounds", a, obs)
		}
	}
}

// A policy given an observation of the wrong size takes the zero action.
func TestPolicyTakesTheZeroActionForAnInvalidObservation(t *testing.T) {
	res, err := Train(context.Background(), cartPoles(t, 1), Config{Iterations: 1, Directions: 2, Top: 1, Seed: 5}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a := res.Policy()([]float64{1}); len(a) != 1 || a[0] != 0 {
		t.Errorf("discrete zero action %v", a)
	}
	pend, err := Train(context.Background(), pendulums(t, 1), Config{Iterations: 1, Directions: 2, Top: 1, Seed: 5}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if a := pend.Policy()([]float64{1}); len(a) != 1 || a[0] != 0 {
		t.Errorf("box zero action %v", a)
	}
}

func TestStatisticsNormalizeTheObservations(t *testing.T) {
	empty := newStats(2)
	mean, sd := empty.meanStd()
	if mean[0] != 0 || sd[0] != 1 || mean[1] != 0 || sd[1] != 1 {
		t.Fatalf("no observations: mean %v sd %v, want the identity", mean, sd)
	}
	if got := normalize([]float64{3, -1}, mean, sd); math.Abs(got[0]-3) > 1e-6 || math.Abs(got[1]+1) > 1e-6 {
		t.Fatalf("the identity normalization gave %v", got)
	}

	s := newStats(1)
	s.add([]float64{1})
	s.add([]float64{3})
	other := newStats(1)
	other.add([]float64{5})
	s.merge(other)
	mean, sd = s.meanStd()
	if math.Abs(mean[0]-3) > 1e-12 || math.Abs(sd[0]-math.Sqrt(8.0/3)) > 1e-12 {
		t.Fatalf("mean %g sd %g of 1, 3, 5", mean[0], sd[0])
	}
}

func TestStdAndParams(t *testing.T) {
	if std(nil) != 0 {
		t.Error("the deviation of nothing is not zero")
	}
	if got := std([]float64{1, 3}); math.Abs(got-1) > 1e-12 {
		t.Errorf("std of 1, 3 is %g", got)
	}

	net, err := newPolicy(2, 1, []int{3}, rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	p := params(net)
	shifted := make([]float64, len(p))
	for j := range shifted {
		shifted[j] = float64(j) * 0.5
	}
	setParams(net, shifted)
	back := params(net)
	for j := range back {
		if back[j] != shifted[j] {
			t.Fatalf("parameter %d: %g, want %g", j, back[j], shifted[j])
		}
	}
}

func TestActionOfClipsTheBox(t *testing.T) {
	if got := actionOf([]float64{0.2, 3, -9}, false, []float64{-1, -1, -1}, []float64{1, 1, 1}); got[0] != 0.2 || got[1] != 1 || got[2] != -1 {
		t.Errorf("clipped action %v", got)
	}
	if got := actionOf([]float64{0.1, 0.9, 0.4}, true, nil, nil); len(got) != 1 || got[0] != 1 {
		t.Errorf("discrete action %v, want the largest output", got)
	}
}

// A linear policy starts at zero. From random weights, seed 23 started with
// one action preferred by far more than the perturbations change: every
// candidate played the same, the update was zero, and the policy stayed at a
// return of 10 for 300 iterations. From zero it solves cart-pole.
func TestLinearPolicyStartsAtZero(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewCartPole(nil) }
	ws, err := pool(4, mk)
	if err != nil {
		t.Fatal(err)
	}
	res, err := Train(context.Background(), ws, Config{Iterations: 300, Seed: 23}, nil)
	if err != nil {
		t.Fatal(err)
	}
	ev, err := mk()
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), ev, res.Policy(), eval.Config{Episodes: 20, Seed: 1001})
	if err != nil {
		t.Fatal(err)
	}
	if sum.MeanReturn < 475 {
		t.Fatalf("seed 23 returns %.1f after 300 iterations, want at least 475", sum.MeanReturn)
	}
}
