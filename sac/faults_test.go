package sac

import (
	"context"
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

// faultyEnv wraps an environment and fails its Reset or Step on demand.
type faultyEnv struct {
	env.Env
	resets, steps int
	failReset     int // the reset with this number (1-based) fails; 0 never fails
	failStep      int // the step with this number (1-based) fails; 0 never fails
	terminateStep int // the step with this number ends its episode by termination
}

var errFault = errors.New("injected fault")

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
	if f.steps == f.terminateStep {
		st.Terminated = true
	}
	return st, err
}

func pendulumWith(t *testing.T, f faultyEnv) *faultyEnv {
	t.Helper()
	inner, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	f.Env = inner
	return &f
}

func smallConfig() Config {
	return Config{TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 500, Hidden: []int{8}, Seed: 2}
}

func TestTrainReportsEnvironmentFaults(t *testing.T) {
	cases := []struct {
		name string
		f    faultyEnv
	}{
		{"reset at start", faultyEnv{failReset: 1}},
		{"step after warm-up", faultyEnv{failStep: 60}},
		{"reset after an episode", faultyEnv{failReset: 2}},
	}
	for _, c := range cases {
		e := pendulumWith(t, c.f)
		if _, err := Train(context.Background(), e, smallConfig()); !errors.Is(err, errFault) {
			t.Errorf("%s: error %v, want the injected fault", c.name, err)
		}
	}
}

func TestTrainRejectsInvalidArchitectureAndEmptyRange(t *testing.T) {
	e := pendulumWith(t, faultyEnv{})
	cfg := smallConfig()
	cfg.Hidden = []int{0}
	if _, err := Train(context.Background(), e, cfg); err == nil {
		t.Error("zero-width hidden layer accepted")
	}

	box, err := space.NewBox([]float64{0}, []float64{0})
	if err != nil {
		t.Fatal(err)
	}
	empty := &boxEnv{Env: e, action: box}
	if _, err := Train(context.Background(), empty, smallConfig()); err == nil {
		t.Error("action range of zero width accepted")
	}
}

// boxEnv replaces the action space of an environment.
type boxEnv struct {
	env.Env
	action space.Space
}

func (b *boxEnv) ActionSpace() space.Space { return b.action }

func TestDeterministicFallsBackOnWrongObservation(t *testing.T) {
	e := pendulumWith(t, faultyEnv{})
	res, err := Train(context.Background(), e, smallConfig())
	if err != nil {
		t.Fatal(err)
	}
	act := Deterministic(res)([]float64{1, 2, 3, 4, 5})
	if len(act) != len(res.Scale) {
		t.Fatalf("fallback action has %d values, want %d", len(act), len(res.Scale))
	}
	for _, v := range act {
		if v != 0 {
			t.Fatalf("fallback action %v, want zeros", act)
		}
	}
}

func TestDiscreteTrainReportsEnvironmentFaults(t *testing.T) {
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 60}, {failReset: 2}} {
		inner, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		f.Env = inner
		cfg := DiscreteConfig{TotalSteps: 300, BatchSize: 16, BufferSize: 500, Hidden: []int{8}, Seed: 2}
		if _, err := TrainDiscrete(context.Background(), &f, cfg); !errors.Is(err, errFault) {
			t.Errorf("failure %+v: error %v, want the injected fault", f, err)
		}
	}
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	cfg := DiscreteConfig{TotalSteps: 300, BatchSize: 16, BufferSize: 500, Hidden: []int{0}, Seed: 2}
	if _, err := TrainDiscrete(context.Background(), inner, cfg); err == nil {
		t.Error("zero-width hidden layer accepted")
	}
}

func TestEnsembleReportsEnvironmentFaults(t *testing.T) {
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 60}, {failReset: 2}} {
		e := pendulumWith(t, f)
		cfg := smallConfig()
		cfg.Critics, cfg.Quantiles, cfg.Drop = 3, 4, 1
		if _, err := Train(context.Background(), e, cfg); !errors.Is(err, errFault) {
			t.Errorf("TQC failure %+v: error %v, want the injected fault", f, err)
		}
	}
	e := pendulumWith(t, faultyEnv{})
	cfg := smallConfig()
	cfg.Hidden = []int{0}
	cfg.CrossQ = true
	if _, err := Train(context.Background(), e, cfg); err == nil {
		t.Error("zero-width hidden layer accepted for CrossQ")
	}
}

func TestTerminalTransitionsTrainEveryVariant(t *testing.T) {
	cases := map[string]Config{
		"sac":    {},
		"tqc":    {Critics: 3, Quantiles: 4, Drop: 1},
		"crossq": {CrossQ: true},
	}
	for name, cfg := range cases {
		e := pendulumWith(t, faultyEnv{terminateStep: 80})
		c := smallConfig()
		c.Critics, c.Quantiles, c.Drop, c.CrossQ = cfg.Critics, cfg.Quantiles, cfg.Drop, cfg.CrossQ
		res, err := Train(context.Background(), e, c)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if res.Updates == 0 {
			t.Fatalf("%s: no updates after a terminal step", name)
		}
	}
}
