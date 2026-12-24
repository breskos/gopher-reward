package recurrent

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

func (o oddActions) ActionSpace() space.Space {
	return oddSpace{o.Env.ActionSpace()}
}

func smallRecurrent(cell string) Config {
	return Config{
		TotalSteps: 400, Cell: cell, Hidden: 8, EpisodesPerUpdate: 2, Epochs: 1, MiniBatch: 2,
		Seed: 4,
	}
}

func TestCellParametersRoundTripAndRejectMismatches(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	g, err := NewGRU(2, 3, 1, rng)
	if err != nil {
		t.Fatal(err)
	}
	l, err := NewLSTM(2, 3, 1, rng)
	if err != nil {
		t.Fatal(err)
	}

	ps := g.Parameters()
	if len(ps) == 0 {
		t.Fatal("GRU has no parameters")
	}
	// The parameters share memory with the network, as documented.
	ps[0][0] += 100
	if g.Parameters()[0][0] != ps[0][0] {
		t.Fatal("Parameters does not share memory with the network")
	}
	ps[0][0] -= 100
	fresh, err := NewGRU(2, 3, 1, rng)
	if err != nil {
		t.Fatal(err)
	}
	if err := fresh.SetParameters(g.Parameters()); err != nil {
		t.Fatal(err)
	}
	if err := fresh.SetParameters(ps[:1]); err == nil {
		t.Error("too few parameter tensors accepted")
	}
	short := g.Parameters()
	short[0] = short[0][:1]
	if err := fresh.SetParameters(short); err == nil {
		t.Error("a tensor of the wrong size accepted")
	}

	lp := l.Parameters()
	if len(lp) == 0 {
		t.Fatal("LSTM has no parameters")
	}
	if err := l.SetParameters(lp); err != nil {
		t.Fatal(err)
	}
	if err := l.SetParameters(lp[:1]); err == nil {
		t.Error("LSTM accepted too few tensors")
	}
	if g.NewGradients() == nil || l.NewGradients() == nil {
		t.Fatal("NewGradients returned nil")
	}
	gc, lc := g.Clone(), l.Clone()
	if gc == g || lc == l {
		t.Fatal("Clone returned the network itself")
	}
	if !equalParams(gc.Parameters(), g.Parameters()) || !equalParams(lc.Parameters(), l.Parameters()) {
		t.Fatal("clones differ from their originals")
	}
	if g.outputSize() != 1 || g.stateSize() != 3 || l.outputSize() != 1 || l.stateSize() != 6 {
		t.Errorf("sizes: gru %d/%d, lstm %d/%d", g.outputSize(), g.stateSize(), l.outputSize(), l.stateSize())
	}
	if err := g.newGrads().(*GRU).SetParameters(nil); err == nil {
		t.Error("gradients accepted an empty parameter list")
	}
}

func TestBackwardRejectsTheWrongGradientType(t *testing.T) {
	g, err := NewGRU(2, 3, 1, rand.New(rand.NewPCG(3, 4)))
	if err != nil {
		t.Fatal(err)
	}
	tr, err := g.forward([][]float64{{0.1, 0.2}})
	if err != nil {
		t.Fatal(err)
	}
	if err := tr.Backward([][]float64{{1}}, "not a gradient"); err == nil {
		t.Error("backward accepted gradients of the wrong type")
	}
}

func TestConfigRejectsInvalidValues(t *testing.T) {
	bad := map[string]Config{
		"no steps":          {Cell: "gru", Hidden: 4},
		"unknown cell":      {TotalSteps: 10, Cell: "rnn", Hidden: 4},
		"no hidden":         {TotalSteps: 10, Cell: "gru", Hidden: -1, EpisodesPerUpdate: 1, Epochs: 1, MiniBatch: 1, Gamma: 0.9, Lambda: 0.9, ClipEpsilon: 0.2},
		"gamma above one":   {TotalSteps: 10, Cell: "gru", Hidden: 4, EpisodesPerUpdate: 1, Epochs: 1, MiniBatch: 1, Gamma: 2, Lambda: 0.9, ClipEpsilon: 0.2},
		"lambda negative":   {TotalSteps: 10, Cell: "gru", Hidden: 4, EpisodesPerUpdate: 1, Epochs: 1, MiniBatch: 1, Gamma: 0.9, Lambda: -1, ClipEpsilon: 0.2},
		"clip out of range": {TotalSteps: 10, Cell: "gru", Hidden: 4, EpisodesPerUpdate: 1, Epochs: 1, MiniBatch: 1, Gamma: 0.9, Lambda: 0.9, ClipEpsilon: 1},
	}
	for name, c := range bad {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	c, err := Config{TotalSteps: 10, Cell: "lstm", EntropyCoef: -1}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.EntropyCoef != 0 {
		t.Errorf("negative entropy coefficient %g, want it disabled", c.EntropyCoef)
	}
}

func TestTrainReportsFaultsAndUnsupportedSpaces(t *testing.T) {
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), oddActions{inner}, smallRecurrent("gru")); err == nil {
		t.Error("action space that is neither discrete nor a box accepted")
	}
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 30}, {failReset: 2}} {
		f := f
		inner, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		f.Env = inner
		if _, err := Train(context.Background(), &f, smallRecurrent("lstm")); !errors.Is(err, errFault) {
			t.Errorf("fault %+v: %v", f, err)
		}
	}
}

func TestContinuousTrainReportsFaults(t *testing.T) {
	for _, f := range []faultyEnv{{failReset: 1}, {failStep: 30}} {
		f := f
		inner, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		f.Env = inner
		cfg := smallRecurrent("gru")
		if _, err := Train(context.Background(), &f, cfg); !errors.Is(err, errFault) {
			t.Errorf("continuous fault %+v: %v", f, err)
		}
	}
}

func TestEvaluateReportsFaults(t *testing.T) {
	inner, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	g, err := NewGRU(4, 4, 2, rand.New(rand.NewPCG(5, 6)))
	if err != nil {
		t.Fatal(err)
	}
	pol := policyOf{g}
	if _, err := Evaluate(&faultyEnv{Env: inner, failReset: 1}, pol, 2, 1); !errors.Is(err, errFault) {
		t.Errorf("evaluation reset: %v", err)
	}
	inner2, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Evaluate(&faultyEnv{Env: inner2, failStep: 5}, pol, 2, 1); !errors.Is(err, errFault) {
		t.Errorf("evaluation step: %v", err)
	}
}

// policyOf adapts a cell to the Policy interface for the tests.
type policyOf struct{ c cell }

func (p policyOf) NewState() State { return p.c.newState() }

func (p policyOf) Step(s State, x []float64) ([]float64, State, error) { return p.c.step(s, x) }

func equalParams(a, b [][]float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if len(a[i]) != len(b[i]) {
			return false
		}
		for j := range a[i] {
			if a[i][j] != b[i][j] {
				return false
			}
		}
	}
	return true
}
