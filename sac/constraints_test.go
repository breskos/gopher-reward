package sac

import (
	"context"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/transition"
)

// pendulumCosts is the pendulum with a 200-step limit and two costs per step: 1
// above 4 rad/s, and the share of the largest torque the step uses.
func pendulumCosts(t *testing.T, n int) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	tl, err := env.TimeLimit(p, 200)
	if err != nil {
		t.Fatal(err)
	}
	e, err := env.WithCosts(tl, n, func(action, obs []float64) []float64 {
		c := []float64{0, math.Min(math.Abs(action[0]), 2) / 2}
		if math.Abs(obs[2]) > 4 {
			c[0] = 1
		}
		return c[:n]
	})
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// One constraint in Constraints is the run of Constraint, bit for bit.
func TestOneOfConstraintsIsConstraint(t *testing.T) {
	cfg := constrained(11, 0, 0.5)
	one, err := Train(context.Background(), costedPendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	list := cfg
	list.Constraint, list.Constraints = nil, []Constraint{{Limit: 0, LearningRate: 0.5}}
	got, err := Train(context.Background(), pendulumCosts(t, 1), list)
	if err != nil {
		t.Fatal(err)
	}
	requireSameSAC(t, one, got)
	if got.Lambda != one.Lambda || len(got.Lambdas) != 1 || got.Lambdas[0] != one.Lambda || len(got.AllCosts) != 1 {
		t.Fatalf("multipliers %v and %v, costs %d rows", got.Lambdas, one.Lambda, len(got.AllCosts))
	}
}

// Two constraints: the one with a limit of zero on a cost the policy pays every
// step raises its multiplier; the one whose limit no episode can reach keeps its
// own at zero. Every episode has a cost for each.
func TestEachConstraintHasItsMultiplier(t *testing.T) {
	cfg := smallSAC(12)
	cfg.TotalSteps = 600
	cfg.Constraints = []Constraint{{Limit: 1000, LearningRate: 0.5}, {Limit: 0, LearningRate: 0.5}}
	res, err := Train(context.Background(), pendulumCosts(t, 2), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Lambdas) != 2 || res.Lambdas[0] != 0 || !(res.Lambdas[1] > 0) || res.Lambda != res.Lambdas[0] {
		t.Fatalf("multipliers %v (Lambda %v)", res.Lambdas, res.Lambda)
	}
	if len(res.AllCosts) != 2 || len(res.AllCosts[0]) != len(res.Returns) || len(res.AllCosts[1]) != len(res.Returns) {
		t.Fatalf("costs of %d constraints for %d episodes", len(res.AllCosts), len(res.Returns))
	}
	for i := range res.Costs {
		if res.Costs[i] != res.AllCosts[0][i] {
			t.Fatal("Costs is not the first row of AllCosts")
		}
	}
}

// A run with two constraints resumes exactly from every checkpoint; a
// checkpoint resumes only with as many constraints as it holds, and a broken
// state of the second constraint is refused.
func TestConstraintsResumeExactly(t *testing.T) {
	cfg := smallSAC(13)
	cfg.TotalSteps = 600
	cfg.Constraints = []Constraint{{Limit: 0, LearningRate: 0.5}, {Limit: 10, KP: 0.5, Smoothing: 0.9}}
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	full, err := Train(context.Background(), pendulumCosts(t, 2), cfg)
	if err != nil {
		t.Fatal(err)
	}
	resume := cfg
	resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
	for _, cp := range cps {
		got, err := Resume(context.Background(), pendulumCosts(t, 2), resume, roundTripSAC(t, cp))
		if err != nil {
			t.Fatalf("resume from %d steps: %v", cp.Steps, err)
		}
		requireSameSAC(t, full, got)
		for k := range full.Lambdas {
			if got.Lambdas[k] != full.Lambdas[k] {
				t.Fatalf("multiplier %d: %v, want %v", k, got.Lambdas[k], full.Lambdas[k])
			}
			if len(got.AllCosts[k]) != len(full.AllCosts[k]) {
				t.Fatalf("constraint %d: %d episode costs, want %d", k, len(got.AllCosts[k]), len(full.AllCosts[k]))
			}
		}
	}
	cp := cps[len(cps)-1]
	if len(cp.ExtraCosts) != 1 {
		t.Fatalf("checkpoint holds %d extra constraints, want 1", len(cp.ExtraCosts))
	}
	one := resume
	one.Constraints, one.Constraint = nil, &Constraint{Limit: 0, LearningRate: 0.5}
	if _, err := Resume(context.Background(), costedPendulum(t), one, roundTripSAC(t, cp)); err == nil {
		t.Error("a checkpoint of two constraints resumed with one")
	}
	none := resume
	none.Constraints = nil
	if _, err := Resume(context.Background(), pendulum(t), none, roundTripSAC(t, cp)); err == nil {
		t.Error("a checkpoint of two constraints resumed without any")
	}
	plainCfg := smallSAC(13)
	plainCfg.TotalSteps, plainCfg.CheckpointEvery = 300, 100
	var plainCP *Checkpoint
	plainCfg.OnCheckpoint = func(c *Checkpoint) error { plainCP = c; return nil }
	if _, err := Train(context.Background(), pendulum(t), plainCfg); err != nil {
		t.Fatal(err)
	}
	plainCP.ExtraCosts = cp.ExtraCosts
	plainCfg.CheckpointEvery, plainCfg.OnCheckpoint = 0, nil
	if _, err := Resume(context.Background(), pendulum(t), plainCfg, plainCP); err == nil {
		t.Error("extra constraints without any constraint were accepted")
	}
	for name, mutate := range map[string]func(*ExtraCostState){
		"critic":     func(x *ExtraCostState) { x.CostCritic = []byte("x") },
		"target":     func(x *ExtraCostState) { x.CostTarget = []byte("x") },
		"shape":      func(x *ExtraCostState) { x.CostTarget = netBytes(mustNet(t, 2)) },
		"optimizer":  func(x *ExtraCostState) { x.CostOpt = []byte("x") },
		"multiplier": func(x *ExtraCostState) { x.Lambda = x.Dual.Lambda + 1 },
		"controller": func(x *ExtraCostState) { x.Dual.Lambda, x.Lambda = math.NaN(), math.NaN() },
		"cost":       func(x *ExtraCostState) { x.EpisodeCost = -1 },
		"nonfinite":  func(x *ExtraCostState) { x.EpisodeCost = math.Inf(1) },
	} {
		back := roundTripSAC(t, cp)
		mutate(&back.ExtraCosts[0])
		if _, err := Resume(context.Background(), pendulumCosts(t, 2), resume, back); err == nil {
			t.Errorf("%s: a broken second constraint was accepted", name)
		}
	}
}

func TestConstraintsChecks(t *testing.T) {
	ctx := context.Background()
	both := smallSAC(1)
	both.Constraint = &Constraint{Limit: 1}
	both.Constraints = []Constraint{{Limit: 1}}
	if _, err := Train(ctx, pendulumCosts(t, 1), both); err == nil || !strings.Contains(err.Error(), "not both") {
		t.Errorf("Constraint and Constraints: %v", err)
	}
	bad := smallSAC(1)
	bad.Constraints = []Constraint{{Limit: 1}, {Limit: -1}}
	if _, err := Train(ctx, pendulumCosts(t, 2), bad); err == nil || !strings.Contains(err.Error(), "Constraints[1]") {
		t.Errorf("a bad second constraint: %v", err)
	}
	three := smallSAC(1)
	three.Constraints = []Constraint{{Limit: 1}, {Limit: 1}, {Limit: 1}}
	if _, err := Train(ctx, pendulumCosts(t, 2), three); err == nil || !strings.Contains(err.Error(), "one constraint per cost") {
		t.Errorf("three constraints for two costs: %v", err)
	}
	plain := smallSAC(1)
	plain.Constraints = []Constraint{{Limit: 1}}
	if _, err := Train(ctx, pendulum(t), plain); err == nil || !strings.Contains(err.Error(), "env.WithCosts") {
		t.Errorf("an environment without costs: %v", err)
	}
	ens := smallSAC(1)
	ens.Quantiles, ens.Critics = 3, 2
	ens.Constraints = []Constraint{{Limit: 1}, {Limit: 1}}
	if _, err := Train(ctx, pendulumCosts(t, 2), ens); err == nil {
		t.Error("Constraints with quantile critics were accepted")
	}
}

// The second multiplier reaches the actor: with a tight second limit the
// actor differs from the run whose second limit never binds, which trains like a
// run with the first constraint only.
func TestTheSecondConstraintMovesTheActor(t *testing.T) {
	run := func(second float64) *Result {
		cfg := smallSAC(14)
		cfg.TotalSteps = 600
		cfg.Constraints = []Constraint{{Limit: 1000, LearningRate: 0.5}, {Limit: second, LearningRate: 0.5}}
		res, err := Train(context.Background(), pendulumCosts(t, 2), cfg)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	loose, tight := run(1e6), run(0)
	if loose.Lambdas[1] != 0 || !(tight.Lambdas[1] > 0) {
		t.Fatalf("second multipliers %v and %v", loose.Lambdas[1], tight.Lambdas[1])
	}
	a, _ := loose.Actor.Predict([]float64{1, 0, 0})
	b, _ := tight.Actor.Predict([]float64{1, 0, 0})
	if a[0] == b[0] && a[1] == b[1] {
		t.Fatal("the tight second constraint left the actor as it was")
	}
}

// The actor follows the gradient of every cost critic: one update with two cost
// critics that differ only in the second one, under the same multipliers, moves
// the actor differently; with the second multiplier at zero the second critic
// does not matter.
func TestTheActorFollowsEveryCostCritic(t *testing.T) {
	const obsDim, dim = 3, 1
	rng := rand.New(rand.NewPCG(5, 6))
	net := func(in, out int) *nn.Network {
		n, err := nn.New(nn.Config{Inputs: in, Hidden: []int{8}, Outputs: out, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rng})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	actor := net(obsDim, 2*dim)
	c1, c2, cq := net(obsDim+dim, 1), net(obsDim+dim, 1), net(obsDim+dim, 1)
	second := []*nn.Network{net(obsDim+dim, 1), net(obsDim+dim, 1)}
	batch := make([]transition.Transition, 8)
	for i := range batch {
		s := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		batch[i] = transition.Transition{State: s, Action: []float64{rng.Float64()*2 - 1}, Reward: -1, NextState: s,
			Probability: 1, Cost: 1, Costs: []float64{1, 0.5}}
	}
	cfg, err := smallSAC(1).withDefaults(dim)
	if err != nil {
		t.Fatal(err)
	}
	after := func(lambda2 float64, k int) []float64 {
		step := func() nn.Step { return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 1e-2} }
		a := actor.Clone()
		x := &extraCost{cq: second[k].Clone(), tq: second[k].Clone(), step: step(), lambda: lambda2}
		_, err := update(batch, update3{
			pred: infer.NewCache(), actor: a, c1: c1.Clone(), c2: c2.Clone(), t1: c1.Clone(), t2: c2.Clone(),
			step1: step(), step2: step(), actorStep: step(), center: []float64{0}, scale: []float64{2},
			alpha: 0.1, cfg: cfg, rng: rand.New(rand.NewPCG(7, 8)),
			cq: cq.Clone(), tq: cq.Clone(), cqStep: step(), lambda: 0.3, extra: []*extraCost{x},
		})
		if err != nil {
			t.Fatal(err)
		}
		y, _ := a.Predict([]float64{0.2, -0.1, 0.4})
		return y
	}
	if a, b := after(0.7, 0), after(0.7, 1); a[0] == b[0] && a[1] == b[1] {
		t.Fatal("two different second cost critics moved the actor the same way")
	}
	if a, b := after(0, 0), after(0, 1); a[0] != b[0] || a[1] != b[1] {
		t.Fatal("the second cost critic moved the actor with its multiplier at zero")
	}
}
