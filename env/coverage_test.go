package env_test

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

var errFault = errors.New("injected fault")

// brokenEnv is a Pendulum whose observations, resets and steps can be broken on demand.
type brokenEnv struct {
	env.Env
	failReset, failStep bool
	shortObs            bool
	obsSpace            space.Space
}

func (b *brokenEnv) ObservationSpace() space.Space {
	if b.obsSpace != nil {
		return b.obsSpace
	}
	return b.Env.ObservationSpace()
}

func (b *brokenEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if b.failReset {
		return nil, errFault
	}
	obs, err := b.Env.Reset(rng)
	if b.shortObs {
		return obs[:1], err
	}
	return obs, err
}

func (b *brokenEnv) Step(a []float64) (env.Step, error) {
	if b.failStep {
		return env.Step{}, errFault
	}
	st, err := b.Env.Step(a)
	if b.shortObs {
		st.Observation = st.Observation[:1]
	}
	return st, err
}

func pendulum(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// oddSpace is an observation space that is not a box.
type oddSpace struct{ space.Space }

func TestStackRejectsBadArguments(t *testing.T) {
	if _, err := env.Stack(nil, 2); err == nil {
		t.Error("nil environment accepted")
	}
	if _, err := env.Stack(pendulum(t), 0); err == nil {
		t.Error("zero frames accepted")
	}
	if _, err := env.Stack(&brokenEnv{Env: pendulum(t), obsSpace: oddSpace{}}, 2); err == nil {
		t.Error("observation space that is not a box accepted")
	}
}

func TestStackReportsFaultsOfTheInnerEnvironment(t *testing.T) {
	st, err := env.Stack(&brokenEnv{Env: pendulum(t), failReset: true}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Reset(rand.New(rand.NewPCG(1, 1))); !errors.Is(err, errFault) {
		t.Errorf("reset: %v", err)
	}

	st, err = env.Stack(&brokenEnv{Env: pendulum(t), failStep: true}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	if _, err := st.Step([]float64{0}); !errors.Is(err, errFault) {
		t.Errorf("step: %v", err)
	}

	st, err = env.Stack(&brokenEnv{Env: pendulum(t), shortObs: true}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Reset(rand.New(rand.NewPCG(1, 1))); err == nil {
		t.Error("reset with a short observation accepted")
	}
}

func TestStackStepRejectsAShortObservation(t *testing.T) {
	inner := &brokenEnv{Env: pendulum(t)}
	st, err := env.Stack(inner, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	inner.shortObs = true
	if _, err := st.Step([]float64{0}); err == nil {
		t.Error("step with a short observation accepted")
	}
}

func TestPoolRejectsBadEnvironmentsAndExposesThem(t *testing.T) {
	if _, err := env.NewPool(); err == nil {
		t.Error("empty pool accepted")
	}
	if _, err := env.NewPool(pendulum(t), nil); err == nil {
		t.Error("nil environment in the pool accepted")
	}
	p, err := env.NewPool(pendulum(t), pendulum(t))
	if err != nil {
		t.Fatal(err)
	}
	if p.Len() != 2 || p.Env(1) == nil {
		t.Fatalf("pool of %d, env 1 %v", p.Len(), p.Env(1))
	}
}
