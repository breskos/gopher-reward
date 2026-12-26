package sac

import (
	"bytes"
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/lagrange"
)

// mustNet returns a small network with the given number of inputs.
func mustNet(t *testing.T, inputs int) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Inputs: inputs, Hidden: []int{4}, Outputs: 1,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// costedPendulum is the pendulum with a 200-step limit that reports a cost of 1
// for every step above 4 rad/s.
func costedPendulum(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	tl, err := env.TimeLimit(p, 200)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.WithCost(tl, func(obs []float64) float64 {
		if math.Abs(obs[2]) > 4 {
			return 1
		}
		return 0
	})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func constrained(seed uint64, limit, lr float64) Config {
	cfg := smallSAC(seed)
	cfg.TotalSteps = 600
	cfg.Constraint = &Constraint{Limit: limit, LearningRate: lr}
	return cfg
}

func TestConstraintDefaultsAndChecks(t *testing.T) {
	c, err := (Constraint{Limit: 3}).withDefaults()
	if err != nil || c.LearningRate != 0.01 {
		t.Fatalf("defaults = %+v, %v; want learning rate 0.01", c, err)
	}
	bad := map[string]Constraint{
		"negative limit": {Limit: -1},
		"NaN limit":      {Limit: math.NaN()},
		"infinite limit": {Limit: math.Inf(1)},
		"negative rate":  {Limit: 1, LearningRate: -0.1},
		"infinite rate":  {Limit: 1, LearningRate: math.Inf(1)},
	}
	for name, b := range bad {
		if _, err := b.withDefaults(); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	q := smallSAC(1)
	q.Quantiles, q.Critics = 3, 2
	q.Constraint = &Constraint{Limit: 1}
	if _, err := Train(context.Background(), costedPendulum(t), q); err == nil || !strings.Contains(err.Error(), "quantile") {
		t.Errorf("a constraint with quantile critics: %v", err)
	}
	cq := smallSAC(1)
	cq.CrossQ, cq.Critics = true, 2
	cq.Constraint = &Constraint{Limit: 1}
	if _, err := Train(context.Background(), costedPendulum(t), cq); err == nil {
		t.Error("a constraint with CrossQ accepted")
	}
}

func TestDualStepMovesAndClips(t *testing.T) {
	c, err := Constraint{Limit: 40, LearningRate: 0.5}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	ctrl := c.controller()
	if got := ctrl.Step(lagrange.FromLambda(0), 50).Lambda; got != 5 {
		t.Errorf("excess 10 at rate 0.5: %v, want 5", got)
	}
	if got := ctrl.Step(lagrange.FromLambda(3), 30).Lambda; got != 0 {
		t.Errorf("below the limit from 3: %v, want 0 (clipped)", got)
	}
	if got := ctrl.Step(lagrange.FromLambda(3), 40).Lambda; got != 3 {
		t.Errorf("at the limit from 3: %v, want 3 (unchanged)", got)
	}
	p, err := Constraint{Limit: 1, KP: 2}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if p.LearningRate != 0 {
		t.Errorf("a proportional controller got the default integral gain %v", p.LearningRate)
	}
	if got := p.controller().Step(lagrange.State{}, 3).Lambda; got != 4 {
		t.Errorf("proportional gain 2 on an excess of 2: %v, want 4", got)
	}
	if _, err := (Constraint{Limit: 1, LearningRate: 0.1, Smoothing: 1}).withDefaults(); err == nil {
		t.Error("smoothing 1 accepted")
	}
}

// TestConstrainedRunNeedsCostReporter refuses a constraint on an environment that
// reports no cost.
func TestConstrainedRunNeedsCostReporter(t *testing.T) {
	cfg := constrained(1, 10, 0.1)
	if _, err := Train(context.Background(), pendulum(t), cfg); !errors.Is(err, errNoCostReport) {
		t.Errorf("no cost reporter: %v", err)
	}
}

// TestConstrainedRunRaisesTheMultiplier runs with a limit of zero: every episode
// that costs anything raises the multiplier, and the run reports the costs.
func TestConstrainedRunRaisesTheMultiplier(t *testing.T) {
	cfg := constrained(2, 0, 0.5)
	res, err := Train(context.Background(), costedPendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Costs) != len(res.Returns) || len(res.Costs) == 0 {
		t.Fatalf("%d costs for %d episodes", len(res.Costs), len(res.Returns))
	}
	if !(res.Lambda > 0) || math.IsInf(res.Lambda, 0) {
		t.Fatalf("multiplier %v, want a positive finite value", res.Lambda)
	}
	anyCost := false
	for _, c := range res.Costs {
		if c < 0 {
			t.Fatalf("negative episode cost %v", c)
		}
		anyCost = anyCost || c > 0
	}
	if !anyCost {
		t.Skip("no episode had a cost in this run; the multiplier test has nothing to see")
	}
}

// TestConstrainedCheckpointResumesExactly resumes a constrained run from each of
// its checkpoints: the cost critic, the multiplier and the episode costs come back.
func TestConstrainedCheckpointResumesExactly(t *testing.T) {
	cfg := constrained(3, 0, 0.5)
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	full, err := Train(context.Background(), costedPendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(cps) == 0 {
		t.Fatal("no checkpoints")
	}
	for _, cp := range cps {
		var buf bytes.Buffer
		if err := cp.Write(&buf); err != nil {
			t.Fatal(err)
		}
		back, err := ReadCheckpoint(&buf)
		if err != nil {
			t.Fatal(err)
		}
		resume := cfg
		resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
		got, err := Resume(context.Background(), costedPendulum(t), resume, back)
		if err != nil {
			t.Fatalf("resume from %d steps: %v", cp.Steps, err)
		}
		requireSameSAC(t, full, got)
		if got.Lambda != full.Lambda {
			t.Errorf("multiplier %v after resume from %d steps, want %v", got.Lambda, cp.Steps, full.Lambda)
		}
		if len(got.Costs) != len(full.Costs) {
			t.Fatalf("%d episode costs after resume, want %d", len(got.Costs), len(full.Costs))
		}
		for i := range full.Costs {
			if got.Costs[i] != full.Costs[i] {
				t.Fatalf("episode cost %d: %v and %v", i, got.Costs[i], full.Costs[i])
			}
		}
	}
}

// TestConstraintMismatchOnResume refuses a checkpoint whose constraint does not
// match the config, in both directions.
func TestConstraintMismatchOnResume(t *testing.T) {
	withC := constrained(4, 0, 0.5)
	withC.CheckpointEvery = 100
	var cps []*Checkpoint
	withC.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	if _, err := Train(context.Background(), costedPendulum(t), withC); err != nil {
		t.Fatal(err)
	}
	plain := smallSAC(4)
	plain.TotalSteps = 600
	if _, err := Resume(context.Background(), costedPendulum(t), plain, cps[0]); err == nil {
		t.Error("a constrained checkpoint resumed without a constraint")
	}
	// The same environment kind on both sides, so that the environment state fits.
	plainCfg := smallSAC(5)
	plainCfg.TotalSteps, plainCfg.CheckpointEvery = 600, 100
	var pcps []*Checkpoint
	plainCfg.OnCheckpoint = func(c *Checkpoint) error {
		pcps = append(pcps, c)
		return nil
	}
	if _, err := Train(context.Background(), costedPendulum(t), plainCfg); err != nil {
		t.Fatal(err)
	}
	if _, err := Resume(context.Background(), costedPendulum(t), constrained(5, 0, 0.5), pcps[0]); err == nil || !strings.Contains(err.Error(), "no cost critic") {
		t.Errorf("an unconstrained checkpoint resumed with a constraint: %v", err)
	}
}

// TestConstraintCorruptStateIsRejected changes the constraint state of a checkpoint.
func TestConstraintCorruptStateIsRejected(t *testing.T) {
	cfg := constrained(6, 0, 0.5)
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	if _, err := Train(context.Background(), costedPendulum(t), cfg); err != nil {
		t.Fatal(err)
	}
	base := cps[0]
	cases := map[string]func(*Checkpoint){
		"cost critic":       func(c *Checkpoint) { c.CostCritic = []byte("x") },
		"cost target":       func(c *Checkpoint) { c.CostTarget = []byte("x") },
		"cost optimizer":    func(c *Checkpoint) { c.CostOpt = []byte("x") },
		"cost size":         func(c *Checkpoint) { c.CostCritic = netBytes(mustNet(t, 1)) },
		"multiplier":        func(c *Checkpoint) { c.Lambda = c.Lambda + 1 },
		"controller state":  func(c *Checkpoint) { c.Dual.Lambda = c.Lambda + 2 },
		"negative integral": func(c *Checkpoint) { c.Dual.Integral = -1 },
		"episode cost":      func(c *Checkpoint) { c.EpisodeCost = -1 },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			c := roundTripSAC(t, base)
			mutate(c)
			var buf bytes.Buffer
			if err := c.Write(&buf); err != nil {
				t.Fatal(err)
			}
			back, err := ReadCheckpoint(&buf)
			if err != nil {
				t.Fatal(err)
			}
			resume := cfg
			resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
			if _, err := Resume(context.Background(), costedPendulum(t), resume, back); err == nil {
				t.Fatal("the run resumed from the changed constraint state")
			}
		})
	}
}

// constrainedRun trains cfg with checkpoints every 100 steps and returns the
// result and the checkpoints.
func constrainedRun(t *testing.T, cfg Config) (*Result, []*Checkpoint) {
	t.Helper()
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	full, err := Train(context.Background(), costedPendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(cps) < 4 {
		t.Fatalf("%d checkpoints, want at least 4", len(cps))
	}
	return full, cps
}

// resumeConstrained resumes cfg from cp after a write and a read.
func resumeConstrained(t *testing.T, cfg Config, cp *Checkpoint, mutate func(*Checkpoint)) *Result {
	t.Helper()
	back := roundTripSAC(t, cp)
	if mutate != nil {
		mutate(back)
	}
	got, err := Resume(context.Background(), costedPendulum(t), cfg, back)
	if err != nil {
		t.Fatalf("resume from %d steps: %v", cp.Steps, err)
	}
	return got
}

// TestPIDCheckpointResumesExactly resumes a run whose multiplier has a
// proportional and a derivative term and an averaged cost, from every
// checkpoint, and compares it with the run that never stopped.
func TestPIDCheckpointResumesExactly(t *testing.T) {
	cfg := constrained(7, 0, 0.1)
	cfg.Constraint.KP, cfg.Constraint.KD, cfg.Constraint.Smoothing = 0.3, 0.2, 0.5
	full, cps := constrainedRun(t, cfg)
	if !(full.Lambda > 0) {
		t.Fatalf("multiplier %v, want it above zero with a limit of zero", full.Lambda)
	}
	for _, cp := range cps {
		if cp.Dual == nil {
			t.Fatalf("checkpoint at %d steps has no controller state", cp.Steps)
		}
		got := resumeConstrained(t, cfg, cp, nil)
		requireSameSAC(t, full, got)
		if got.Lambda != full.Lambda {
			t.Errorf("multiplier %v after resume from %d steps, want %v", got.Lambda, cp.Steps, full.Lambda)
		}
	}
}

// TestCheckpointWithoutControllerStateResumes reads a checkpoint written before
// the controller state existed: plain dual ascent continues from Lambda.
func TestCheckpointWithoutControllerStateResumes(t *testing.T) {
	cfg := constrained(8, 0, 0.5)
	full, cps := constrainedRun(t, cfg)
	cp := cps[len(cps)-1]
	got := resumeConstrained(t, cfg, cp, func(c *Checkpoint) { c.Dual = nil })
	requireSameSAC(t, full, got)
	if got.Lambda != full.Lambda {
		t.Errorf("multiplier %v after resume without controller state, want %v", got.Lambda, full.Lambda)
	}
}
