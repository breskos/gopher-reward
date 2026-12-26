package dqn

import (
	"context"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

func dials(t *testing.T) env.Env {
	t.Helper()
	d, err := envs.NewDials()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// smallBranch is a short run on the dials environment.
func smallBranch(seed uint64) Config {
	return Config{
		TotalSteps: 3000, Hidden: []int{32}, BufferSize: 2000, BatchSize: 32, Warmup: 200,
		TargetEvery: 100, LearningRate: 1e-3, Seed: seed, EpsilonSteps: 1500,
	}
}

func TestBranchingLearnsTheDials(t *testing.T) {
	res, err := TrainBranching(context.Background(), dials(t), smallBranch(1))
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != 3000 || res.Updates == 0 {
		t.Fatalf("steps %d, updates %d", res.Steps, res.Updates)
	}
	if len(res.Sizes) != 2 || res.Sizes[0] != envs.DialsSettings {
		t.Fatalf("sizes %v", res.Sizes)
	}
	// the greedy policy plays the target: half a point per dial, ten steps
	policy := BranchGreedy(res.Q, res.Sizes)
	e := dials(t)
	obs, err := e.Reset(rand.New(rand.NewPCG(9, 9)))
	if err != nil {
		t.Fatal(err)
	}
	total := 0.0
	for range 10 {
		st, err := e.Step(policy(obs))
		if err != nil {
			t.Fatal(err)
		}
		total += st.Reward
		obs = st.Observation
	}
	if total < 9 {
		t.Errorf("greedy return %v after training, want at least 9 of 10", total)
	}
}

func TestBranchingIsDeterministic(t *testing.T) {
	a, err := TrainBranching(context.Background(), dials(t), smallBranch(2))
	if err != nil {
		t.Fatal(err)
	}
	b, err := TrainBranching(context.Background(), dials(t), smallBranch(2))
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Returns) != len(b.Returns) {
		t.Fatalf("episodes %d and %d", len(a.Returns), len(b.Returns))
	}
	for i := range a.Returns {
		if a.Returns[i] != b.Returns[i] {
			t.Fatalf("return %d: %v and %v", i, a.Returns[i], b.Returns[i])
		}
	}
}

func TestBranchingRefusesOtherSpacesAndOptions(t *testing.T) {
	cart, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := TrainBranching(context.Background(), cart, smallBranch(1)); err == nil || !strings.Contains(err.Error(), "multi-discrete") {
		t.Errorf("a discrete space: %v", err)
	}
	refused := map[string]func(*Config){
		"Dueling":     func(c *Config) { c.Dueling = true },
		"Noisy":       func(c *Config) { c.Noisy = true },
		"Quantiles":   func(c *Config) { c.Quantiles = 3 },
		"Double":      func(c *Config) { c.Double = true },
		"Prioritized": func(c *Config) { c.Prioritized = true },
		"NSteps":      func(c *Config) { c.NSteps = 3 },
		"Relabel":     func(c *Config) { c.Relabel = func(ep []transition.Transition) []transition.Transition { return nil } },
		"KeepBest":    func(c *Config) { c.KeepBest = true },
		"ActionMask":  func(c *Config) { c.ActionMask = func([]float64) []bool { return nil } },
		"Checkpoint":  func(c *Config) { c.CheckpointEvery = 10; c.OnCheckpoint = func(*Checkpoint) error { return nil } },
	}
	for name, mod := range refused {
		cfg := smallBranch(1)
		mod(&cfg)
		if _, err := TrainBranching(context.Background(), dials(t), cfg); err == nil {
			t.Errorf("%s accepted by TrainBranching", name)
		}
	}
	bad := smallBranch(1)
	bad.TotalSteps = 0
	if _, err := TrainBranching(context.Background(), dials(t), bad); err == nil {
		t.Error("no steps accepted")
	}
}

// TestBranchingDictObservationMatchesFlat trains on the flat and the dictionary
// form of the dials environment with the same seed and expects the same returns.
func TestBranchingDictObservationMatchesFlat(t *testing.T) {
	dict, err := envs.NewDialsDict()
	if err != nil {
		t.Fatal(err)
	}
	flat, err := TrainBranching(context.Background(), dials(t), smallBranch(3))
	if err != nil {
		t.Fatal(err)
	}
	structured, err := TrainBranching(context.Background(), dict, smallBranch(3))
	if err != nil {
		t.Fatal(err)
	}
	if len(flat.Returns) != len(structured.Returns) {
		t.Fatalf("episodes %d and %d", len(flat.Returns), len(structured.Returns))
	}
	for i := range flat.Returns {
		if flat.Returns[i] != structured.Returns[i] {
			t.Fatalf("return %d differs: %v and %v", i, flat.Returns[i], structured.Returns[i])
		}
	}
}
