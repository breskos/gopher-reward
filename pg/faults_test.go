package pg

import (
	"context"
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

var errFault = errors.New("injected fault")

// faultyEnv fails its Reset or Step on demand.
type faultyEnv struct {
	env.Env
	resets, steps int
	failReset     int
	failStep      int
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
	return f.Env.Step(a)
}

// oddSpace is an action space that is neither discrete nor a box.
type oddSpace struct{ space.Space }

type oddActions struct{ env.Env }

func (o oddActions) ActionSpace() space.Space { return oddSpace{o.Env.ActionSpace()} }

func cartpoleFaults(t *testing.T, f faultyEnv) *faultyEnv {
	t.Helper()
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	f.Env = inner
	return &f
}

func tinyPG(m Method) Config {
	return Config{Method: m, TotalSteps: 300, Hidden: []int{8}, Seed: 2}
}

func TestTrainRejectsUnsupportedSpacesAndReportsFaults(t *testing.T) {
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), oddActions{inner}, tinyPG(PPO), nil); err == nil {
		t.Error("action space that is neither discrete nor a box accepted")
	}
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 40}, {failReset: 2}} {
		for _, m := range []Method{PPO, A2C} {
			if _, err := Train(context.Background(), cartpoleFaults(t, f), tinyPG(m), nil); !errors.Is(err, errFault) {
				t.Errorf("%v fault %+v: %v", m, f, err)
			}
		}
	}
	pend, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), &faultyEnv{Env: pend, failStep: 40}, tinyPG(PPO), nil); !errors.Is(err, errFault) {
		t.Errorf("continuous fault: %v", err)
	}
}

func TestConfigRejectsBadEpochsAndMethods(t *testing.T) {
	bad := map[string]Config{
		"no method":       {TotalSteps: 10},
		"negative epochs": {Method: PPO, TotalSteps: 10, Epochs: -1},
	}
	for name, c := range bad {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	got, err := Config{Method: PPO, TotalSteps: 10, EntropyCoefEnd: -1}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if got.EntropyCoefEnd != 0 {
		t.Errorf("negative final entropy coefficient %g, want 0", got.EntropyCoefEnd)
	}
}
