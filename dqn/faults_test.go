package dqn

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

var errFault = errors.New("injected fault")

// faultyEnv wraps an environment and fails or corrupts it on demand.
type faultyEnv struct {
	env.Env
	resets, steps int
	failReset     int // reset number that fails (1-based); 0 never
	failStep      int // step number that fails (1-based); 0 never
	nanStep       int // step number whose observation is NaN; 0 never
}

func (f *faultyEnv) Reset(rng *rand.Rand) ([]float64, error) {
	f.resets++
	if f.resets == f.failReset {
		return nil, errFault
	}
	return f.Env.Reset(rng)
}

func (f *faultyEnv) Step(a []float64) (env.Step, error) {
	f.steps++
	if f.steps == f.failStep {
		return env.Step{}, errFault
	}
	st, err := f.Env.Step(a)
	if f.steps == f.nanStep {
		st.Observation = []float64{math.NaN(), 0, 0, 0}
	}
	return st, err
}

func cartpoleWith(t *testing.T, f faultyEnv) *faultyEnv {
	t.Helper()
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	f.Env = inner
	return &f
}

func tinyConfig() Config {
	return Config{TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 500, Hidden: []int{8}, Seed: 3}
}

func TestTrainRejectsContinuousActionsAndReportsFaults(t *testing.T) {
	pend, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), pend, tinyConfig()); err == nil || !strings.Contains(err.Error(), "discrete") {
		t.Fatalf("continuous action space accepted: %v", err)
	}
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 70}, {failReset: 2}, {nanStep: 70}} {
		f := f
		e := cartpoleWith(t, f)
		if _, err := Train(context.Background(), e, tinyConfig()); err == nil {
			t.Errorf("fault %+v not reported", f)
		}
	}
}

func TestTrainRejectsBadNetworks(t *testing.T) {
	e := cartpoleWith(t, faultyEnv{})
	cfg := tinyConfig()
	cfg.Hidden = []int{0}
	if _, err := Train(context.Background(), e, cfg); err == nil {
		t.Error("zero-width hidden layer accepted")
	}
	cfg = tinyConfig()
	cfg.Hidden = []int{0}
	cfg.Dueling = true
	if _, err := Train(context.Background(), cartpoleWith(t, faultyEnv{}), cfg); err == nil {
		t.Error("zero-width dueling network accepted")
	}
}

func TestBadMaskIsReported(t *testing.T) {
	e := cartpoleWith(t, faultyEnv{})
	cfg := tinyConfig()
	cfg.TotalSteps = 400
	cfg.ActionMask = func(obs []float64) []bool { return []bool{} } // wrong length
	if _, err := Train(context.Background(), e, cfg); err == nil || !strings.Contains(err.Error(), "ActionMask") {
		t.Fatalf("bad mask: %v", err)
	}
}

func TestCheckScoreReportsAFailingCheckEnvironment(t *testing.T) {
	e := cartpoleWith(t, faultyEnv{})
	cfg := tinyConfig()
	cfg.TotalSteps = 400
	cfg.CheckEvery = 100
	cfg.CheckEpisodes = 1
	cfg.KeepBest = true
	cfg.CheckEnv = func() env.Env { return cartpoleWith(t, faultyEnv{failReset: 1}) }
	if _, err := Train(context.Background(), e, cfg); !errors.Is(err, errFault) {
		t.Fatalf("failing check environment: %v, want the injected fault", err)
	}
}

func TestWithDefaultsRejectsBadValues(t *testing.T) {
	cases := map[string]Config{
		"zero learning rate is defaulted, NaN is not": {LearningRate: math.NaN(), TotalSteps: 10},
		"infinite learning rate":                      {LearningRate: math.Inf(1), TotalSteps: 10},
		"buffer below batch":                          {BufferSize: 4, BatchSize: 8, TotalSteps: 10},
		"n-step zero":                                 {NSteps: -1, TotalSteps: 10},
		"priority alpha out of range":                 {Prioritized: true, PriorityAlpha: 2, TotalSteps: 10},
		"priority beta out of range":                  {Prioritized: true, PriorityBeta: 2, TotalSteps: 10},
		"negative quantiles":                          {Quantiles: -1, TotalSteps: 10},
		"negative check interval":                     {KeepBest: true, CheckEvery: -1, CheckEnv: func() env.Env { return nil }, TotalSteps: 10},
	}
	for name, c := range cases {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	got, err := Config{TotalSteps: 10, Prioritized: true}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if got.PriorityAlpha != 0.6 || got.PriorityBeta != 0.4 {
		t.Errorf("priority defaults %g and %g", got.PriorityAlpha, got.PriorityBeta)
	}
}

func TestReplayRejectsNonFiniteStates(t *testing.T) {
	cfg := tinyConfig()
	cfg.TotalSteps = 80
	e := cartpoleWith(t, faultyEnv{nanStep: 60})
	if _, err := Train(context.Background(), e, cfg); err == nil || !strings.Contains(err.Error(), "not finite") {
		t.Fatalf("NaN observation: %v", err)
	}
}

func TestTrainWithNoisyNetworksAndBadMask(t *testing.T) {
	e := cartpoleWith(t, faultyEnv{})
	cfg := tinyConfig()
	cfg.Noisy = true
	cfg.ActionMask = func(obs []float64) []bool { return []bool{true} } // one entry for two actions
	if _, err := Train(context.Background(), e, cfg); err == nil {
		t.Fatal("bad mask with noisy networks accepted")
	}
}
