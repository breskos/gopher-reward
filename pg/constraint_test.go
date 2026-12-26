package pg

import (
	"bytes"
	"context"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
)

// cartPoleWithCost is cart-pole with a cost of 1 while the cart is more than one
// unit from the centre; it snapshots like the cart-pole it wraps.
func cartPoleWithCost(t *testing.T) env.Env {
	t.Helper()
	return cartPoleCostAbove(t, 1)
}

// cartPoleCostAbove is cart-pole with a cost of 1 while the cart is more than
// limit from the centre.
func cartPoleCostAbove(t *testing.T, limit float64) env.Env {
	t.Helper()
	c := mustCartPole(t)
	e, err := env.WithCost(c, func(obs []float64) float64 {
		if math.Abs(obs[0]) > limit {
			return 1
		}
		return 0
	})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func TestConstraintDefaultsAndChecks(t *testing.T) {
	c, err := Constraint{Limit: 5}.withDefaults()
	if err != nil || c.LearningRate != 0.01 {
		t.Fatalf("defaults: %+v, %v", c, err)
	}
	for _, bad := range []Constraint{
		{Limit: -1},
		{Limit: math.NaN()},
		{Limit: math.Inf(1)},
		{Limit: 1, LearningRate: -0.1},
		{Limit: 1, LearningRate: math.NaN()},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%+v: no error", bad)
		}
	}

	cfg := smallConfig(PPO, 1)
	cfg.Constraint = &Constraint{Limit: 5}
	if _, err := Train(context.Background(), cartPoleWithCost(t), cfg, nil); err != nil {
		t.Fatalf("a valid constraint: %v", err)
	}

	cfg = smallConfig(A2C, 1)
	cfg.Constraint = &Constraint{Limit: 5}
	if _, err := Train(context.Background(), cartPoleWithCost(t), cfg, nil); err == nil || !strings.Contains(err.Error(), "PPO") {
		t.Errorf("A2C with a constraint: %v", err)
	}

	cfg = smallConfig(PPO, 1)
	cfg.Constraint = &Constraint{Limit: 5}
	if _, err := Train(context.Background(), mustCartPole(t), cfg, nil); err == nil || !strings.Contains(err.Error(), "env.WithCost") {
		t.Errorf("an environment without cost: %v", err)
	}

	cfg = smallConfig(PPO, 1)
	cfg.Constraint = &Constraint{Limit: math.NaN()}
	if _, err := Train(context.Background(), cartPoleWithCost(t), cfg, nil); err == nil {
		t.Error("a NaN limit gave no error")
	}
}

func TestDualAscentMovesTheMultiplier(t *testing.T) {
	l := newLagrange(Constraint{Limit: 10, LearningRate: 0.1}, nil, nilStep())

	if m := l.dual(); !math.IsNaN(m) || l.lambda != 0 {
		t.Fatalf("no finished episode: mean %v, lambda %v; want NaN and 0", m, l.lambda)
	}
	l.finished = []float64{30}
	if m := l.dual(); m != 30 || math.Abs(l.lambda-2) > 1e-12 {
		t.Fatalf("cost 30 over a limit of 10: mean %v, lambda %v; want 30 and 2", m, l.lambda)
	}
	if len(l.finished) != 0 {
		t.Fatal("the finished episodes were not used up")
	}
	l.finished = []float64{0}
	l.dual()
	if l.lambda != 1 {
		t.Fatalf("cost 0 under the limit: lambda %v, want 1", l.lambda)
	}
	l.finished = []float64{0}
	l.lambda = 0.05
	l.dual()
	if l.lambda != 0 {
		t.Fatalf("lambda must stay at zero or more, got %v", l.lambda)
	}
}

func nilStep() nn.Step { return nn.Step{} }

func TestConstrainedRunResumesExactly(t *testing.T) {
	cfg := smallConfig(PPO, 12)
	// The cost is 1 on almost every step and the limit is zero, so the multiplier
	// grows in each rollout and the resume has a multiplier to restore.
	cfg.Constraint = &Constraint{Limit: 0, LearningRate: 0.5}
	full, cps := trainWithCheckpoints(t, cartPoleCostAbove(t, 1e-9), cfg, 4)
	if full.Lambda <= 0 {
		t.Fatalf("the multiplier stayed at %v; the test needs it above zero", full.Lambda)
	}
	for _, cp := range cps {
		back := roundTrip(t, cp)
		got, err := Resume(context.Background(), cartPoleCostAbove(t, 1e-9), cfg, back, nil)
		if err != nil {
			t.Fatalf("resume from update %d: %v", cp.Updates(), err)
		}
		requireSameRun(t, full, got, cartPoleInputs)
		if got.Lambda != full.Lambda {
			t.Fatalf("lambda after resume %v, want %v", got.Lambda, full.Lambda)
		}
	}
}

func TestConstraintMismatchOnResume(t *testing.T) {
	plain := smallConfig(PPO, 13)
	_, cps := trainWithCheckpoints(t, mustCartPole(t), plain, 8)
	withC := plain
	withC.Constraint = &Constraint{Limit: 3}
	if _, err := Resume(context.Background(), cartPoleWithCost(t), withC, cps[0], nil); err == nil {
		t.Error("a checkpoint without constraint resumed with one")
	}

	cfg := smallConfig(PPO, 13)
	cfg.Constraint = &Constraint{Limit: 3}
	_, cps = trainWithCheckpoints(t, cartPoleWithCost(t), cfg, 8)
	if _, err := Resume(context.Background(), mustCartPole(t), plain, cps[0], nil); err == nil {
		t.Error("a checkpoint with constraint resumed without one")
	}
}

func TestConstraintCheckpointHoldsTheCostState(t *testing.T) {
	cfg := smallConfig(PPO, 14)
	cfg.Constraint = &Constraint{Limit: 3}
	_, cps := trainWithCheckpoints(t, cartPoleWithCost(t), cfg, 8)
	var buf bytes.Buffer
	if err := cps[0].Write(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"cost_critic"`) {
		t.Fatal("the checkpoint of a constrained run holds no cost critic")
	}
	cp, err := ReadCheckpoint(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if cp.costCritic == nil || cp.costOpt == nil {
		t.Fatal("the cost critic or its optimizer was lost in the round trip")
	}
}

// TestPIDConstrainedRunResumesExactly resumes a run whose multiplier has a
// proportional and a derivative term and an averaged cost, from every
// checkpoint.
func TestPIDConstrainedRunResumesExactly(t *testing.T) {
	cfg := smallConfig(PPO, 15)
	cfg.Constraint = &Constraint{Limit: 0, LearningRate: 0.1, KP: 0.3, KD: 0.2, Smoothing: 0.5}
	full, cps := trainWithCheckpoints(t, cartPoleCostAbove(t, 1e-9), cfg, 4)
	if full.Lambda <= 0 {
		t.Fatalf("the multiplier stayed at %v; the test needs it above zero", full.Lambda)
	}
	for _, cp := range cps {
		back := roundTrip(t, cp)
		if back.dual == nil {
			t.Fatalf("checkpoint at update %d has no controller state", cp.Updates())
		}
		got, err := Resume(context.Background(), cartPoleCostAbove(t, 1e-9), cfg, back, nil)
		if err != nil {
			t.Fatalf("resume from update %d: %v", cp.Updates(), err)
		}
		requireSameRun(t, full, got, cartPoleInputs)
		if got.Lambda != full.Lambda {
			t.Fatalf("lambda after resume %v, want %v", got.Lambda, full.Lambda)
		}
	}
}

// TestConstraintCheckpointWithoutControllerResumes reads a checkpoint written
// before the controller state existed: dual ascent continues from the multiplier.
func TestConstraintCheckpointWithoutControllerResumes(t *testing.T) {
	cfg := smallConfig(PPO, 16)
	cfg.Constraint = &Constraint{Limit: 0, LearningRate: 0.5}
	full, cps := trainWithCheckpoints(t, cartPoleCostAbove(t, 1e-9), cfg, 4)
	back := roundTrip(t, cps[len(cps)-1])
	back.dual = nil
	got, err := Resume(context.Background(), cartPoleCostAbove(t, 1e-9), cfg, back, nil)
	if err != nil {
		t.Fatal(err)
	}
	requireSameRun(t, full, got, cartPoleInputs)
	if got.Lambda != full.Lambda {
		t.Fatalf("lambda after resume %v, want %v", got.Lambda, full.Lambda)
	}
}

// TestConstraintCheckpointRejectsBadController changes the controller state.
func TestConstraintCheckpointRejectsBadController(t *testing.T) {
	cfg := smallConfig(PPO, 17)
	cfg.Constraint = &Constraint{Limit: 0, LearningRate: 0.5}
	_, cps := trainWithCheckpoints(t, cartPoleCostAbove(t, 1e-9), cfg, 4)
	cases := map[string]func(c *Checkpoint){
		"multiplier differs": func(c *Checkpoint) { c.dual.Lambda = c.lambda + 1 },
		"negative integral":  func(c *Checkpoint) { c.dual.Integral = -1 },
		"negative cost":      func(c *Checkpoint) { c.episodeCost = -1 },
	}
	for name, mutate := range cases {
		back := roundTrip(t, cps[len(cps)-1])
		mutate(back)
		if _, err := Resume(context.Background(), cartPoleCostAbove(t, 1e-9), cfg, back, nil); err == nil {
			t.Errorf("%s: resumed", name)
		}
	}
}
