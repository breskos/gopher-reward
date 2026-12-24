package td3

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

var errFault = errors.New("injected fault")

// faultyEnv fails its Reset or Step on demand, or ends an episode by termination.
type faultyEnv struct {
	env.Env
	resets, steps int
	failReset     int
	failStep      int
	terminateStep int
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
	if f.steps == f.terminateStep {
		st.Terminated = true
	}
	return st, err
}

func pendulumEnv(t *testing.T, f faultyEnv) *faultyEnv {
	t.Helper()
	inner, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	f.Env = inner
	return &f
}

func tinyTD3() Config {
	return Config{TotalSteps: 300, Warmup: 50, BatchSize: 16, BufferSize: 500, Hidden: []int{8}, Seed: 3}
}

func TestTrainReportsEnvironmentFaults(t *testing.T) {
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 70}, {failReset: 2}} {
		e := pendulumEnv(t, f)
		if _, err := Train(context.Background(), e, tinyTD3()); !errors.Is(err, errFault) {
			t.Errorf("fault %+v: %v", f, err)
		}
	}
}

func TestTerminalTransitionsTrain(t *testing.T) {
	e := pendulumEnv(t, faultyEnv{terminateStep: 80})
	res, err := Train(context.Background(), e, tinyTD3())
	if err != nil {
		t.Fatal(err)
	}
	if res.Updates == 0 {
		t.Fatal("no updates after a terminal step")
	}
}

func TestTrainRejectsBadConfigurations(t *testing.T) {
	bad := map[string]Config{
		"zero learning rate NaN": {TotalSteps: 10, LearningRate: math.NaN()},
		"policy delay negative":  {TotalSteps: 10, PolicyDelay: -1},
		"conservative samples":   {TotalSteps: 10, ConservativeWeight: 1, ConservativeSamples: -1},
		"no steps":               {},
	}
	for name, c := range bad {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestTrainOfflineValidatesItsInputs(t *testing.T) {
	box, err := space.NewBox([]float64{-1}, []float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := TrainOffline(context.Background(), nil, box, Config{TotalSteps: 10}); err == nil {
		t.Error("empty log accepted")
	}
	data := []transition.Transition{{State: []float64{0, 0, 0}, Action: []float64{0}, NextState: []float64{0, 0, 0}, Probability: 1}}
	if _, err := TrainOffline(context.Background(), data, box, Config{TotalSteps: 10, Hidden: []int{0}}); err == nil {
		t.Error("zero-width hidden layer accepted")
	}
	if _, err := TrainOffline(context.Background(), data, box, Config{TotalSteps: -1}); err == nil {
		t.Error("negative steps accepted")
	}
}
