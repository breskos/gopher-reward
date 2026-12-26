package dqn

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

// rotaryDials is a test environment with two dials of three settings whose
// target turns with the step count, so a step needs no random source and the
// state fits in a snapshot. Reset draws the starting offset.
type rotaryDials struct {
	offset, steps int
	ready         bool
}

const rotaryHorizon = 10

func (d *rotaryDials) ObservationSpace() space.Space {
	b, _ := space.NewBox(make([]float64, 6), []float64{1, 1, 1, 1, 1, 1})
	return b
}

func (d *rotaryDials) ActionSpace() space.Space {
	m, _ := space.NewMultiDiscrete(3, 3)
	return m
}

func (d *rotaryDials) target(k int) int { return (d.offset + d.steps + k) % 3 }

func (d *rotaryDials) obs() []float64 {
	o := make([]float64, 6)
	o[d.target(0)] = 1
	o[3+d.target(1)] = 1
	return o
}

func (d *rotaryDials) Reset(rng *rand.Rand) ([]float64, error) {
	d.offset, d.steps, d.ready = rng.IntN(3), 0, true
	return d.obs(), nil
}

func (d *rotaryDials) Step(a []float64) (env.Step, error) {
	if !d.ready {
		return env.Step{}, errors.New("rotaryDials: Step before Reset")
	}
	r := 0.0
	for k := range 2 {
		if int(a[k]) == d.target(k) {
			r += 0.5
		}
	}
	d.steps++
	done := d.steps >= rotaryHorizon
	if done {
		d.ready = false
	}
	return env.Step{Observation: d.obs(), Reward: r, Truncated: done}, nil
}

func (d *rotaryDials) Snapshot() ([]byte, error) {
	return json.Marshal([3]int{d.offset, d.steps, map[bool]int{false: 0, true: 1}[d.ready]})
}

func (d *rotaryDials) Restore(b []byte) error {
	var s [3]int
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("rotaryDials: %w", err)
	}
	d.offset, d.steps, d.ready = s[0], s[1], s[2] == 1
	return nil
}

func smallBranching(seed uint64) Config {
	return Config{TotalSteps: 1200, Warmup: 100, BatchSize: 16, Hidden: []int{16}, BufferSize: 2000, Seed: seed}
}

// branchRun trains cfg with a checkpoint every 195 steps, which falls inside
// episodes of ten steps, and returns the result and the checkpoints after a
// write and a read.
func branchRun(t *testing.T, e env.Env, cfg Config) (*BranchResult, []*BranchCheckpoint) {
	t.Helper()
	cfg.CheckpointEvery = 195
	var cps []*BranchCheckpoint
	cfg.OnBranchCheckpoint = func(c *BranchCheckpoint) error {
		cps = append(cps, roundTripBranch(t, c))
		return nil
	}
	res, err := TrainBranching(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if len(cps) != 6 {
		t.Fatalf("%d checkpoints, want 6", len(cps))
	}
	return res, cps
}

func roundTripBranch(t *testing.T, c *BranchCheckpoint) *BranchCheckpoint {
	t.Helper()
	var buf bytes.Buffer
	if err := c.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadBranchCheckpoint(&buf)
	if err != nil {
		t.Fatal(err)
	}
	return back
}

func requireSameBranch(t *testing.T, want, got *BranchResult) {
	t.Helper()
	if got.Steps != want.Steps || got.Updates != want.Updates || len(got.Returns) != len(want.Returns) {
		t.Fatalf("steps %d updates %d returns %d, want %d %d %d", got.Steps, got.Updates, len(got.Returns), want.Steps, want.Updates, len(want.Returns))
	}
	for i := range want.Returns {
		if got.Returns[i] != want.Returns[i] {
			t.Fatalf("return %d: %v, want %v", i, got.Returns[i], want.Returns[i])
		}
	}
	for _, x := range [][]float64{{1, 0, 0, 0, 1, 0}, {0, 0, 1, 1, 0, 0}, {0, 1, 0, 0, 0, 1}} {
		a, err := want.Q.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		b, err := got.Q.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("output %d for %v: %v, want %v", i, x, b[i], a[i])
			}
		}
	}
}

func TestBranchingResumeMatchesUninterruptedRun(t *testing.T) {
	for _, tau := range []float64{0, 0.01} {
		cfg := smallBranching(3)
		cfg.TargetTau = tau
		full, cps := branchRun(t, &rotaryDials{}, cfg)
		for _, cp := range cps {
			if !cp.HasEnvState() {
				t.Fatal("the test environment has a snapshot, the checkpoint must hold it")
			}
			got, err := ResumeBranching(context.Background(), &rotaryDials{}, cfg, cp)
			if err != nil {
				t.Fatalf("tau %v, resume from %d steps: %v", tau, cp.Steps, err)
			}
			requireSameBranch(t, full, got)
		}
	}
}

func TestBranchingResumeWithoutSnapshotStartsANewEpisode(t *testing.T) {
	cfg := smallBranching(4)
	_, cps := branchRun(t, newDials(t), cfg)
	cp := cps[2]
	if cp.HasEnvState() {
		t.Fatal("dials has no snapshot, the checkpoint must not claim one")
	}
	got, err := ResumeBranching(context.Background(), newDials(t), cfg, cp)
	if err != nil {
		t.Fatal(err)
	}
	if got.Steps != cfg.TotalSteps || len(got.Returns) <= len(cp.Returns) {
		t.Fatalf("resumed run: %d steps and %d returns, want %d steps and more than %d returns", got.Steps, len(got.Returns), cfg.TotalSteps, len(cp.Returns))
	}
}

func TestBranchingCheckpointErrorsStopTheRun(t *testing.T) {
	cfg := smallBranching(5)
	cfg.CheckpointEvery = 200
	stop := errors.New("disk full")
	cfg.OnBranchCheckpoint = func(*BranchCheckpoint) error { return stop }
	res, err := TrainBranching(context.Background(), &rotaryDials{}, cfg)
	if !errors.Is(err, stop) || res.Steps != 200 {
		t.Fatalf("err %v after %d steps, want the callback's error at step 200", err, res.Steps)
	}
}

func TestBranchingCheckpointConfig(t *testing.T) {
	cfg := smallBranching(6)
	cfg.CheckpointEvery = 100
	if _, err := TrainBranching(context.Background(), &rotaryDials{}, cfg); err == nil {
		t.Error("CheckpointEvery without a callback accepted")
	}
	cfg.OnCheckpoint = func(*Checkpoint) error { return nil }
	if _, err := TrainBranching(context.Background(), &rotaryDials{}, cfg); err == nil || !strings.Contains(err.Error(), "OnBranchCheckpoint") {
		t.Errorf("TrainBranching with only OnCheckpoint: %v", err)
	}
	plain := Config{TotalSteps: 10, CheckpointEvery: 5, OnBranchCheckpoint: func(*BranchCheckpoint) error { return nil }}
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), e, plain); err == nil || !strings.Contains(err.Error(), "OnCheckpoint") {
		t.Errorf("Train with only OnBranchCheckpoint: %v", err)
	}
	if _, err := ResumeBranching(context.Background(), &rotaryDials{}, smallBranching(6), nil); err == nil {
		t.Error("ResumeBranching without a checkpoint accepted")
	}
}

func TestBranchingCheckpointCorruptionIsRejected(t *testing.T) {
	cfg := smallBranching(7)
	_, cps := branchRun(t, &rotaryDials{}, cfg)
	base := cps[3]
	cases := map[string]func(c *BranchCheckpoint){
		"sizes":          func(c *BranchCheckpoint) { c.Sizes = []int{3, 4} },
		"negative steps": func(c *BranchCheckpoint) { c.Steps = -1 },
		"updates":        func(c *BranchCheckpoint) { c.Updates = c.Steps + 1 },
		"network":        func(c *BranchCheckpoint) { c.Q = []byte("x") },
		"target":         func(c *BranchCheckpoint) { c.Target = []byte("x") },
		"network shape":  func(c *BranchCheckpoint) { c.Q = netBytes(mustBranchNet(t, 5, 6)) },
		"target shape":   func(c *BranchCheckpoint) { c.Target = netBytes(mustBranchNet(t, 6, 5)) },
		"optimizer":      func(c *BranchCheckpoint) { c.Optimizer = []byte("x") },
		"replay":         func(c *BranchCheckpoint) { c.Replay.Capacity = -1 },
		"replay size":    func(c *BranchCheckpoint) { c.Replay.Capacity = 1000 },
		"env rng":        func(c *BranchCheckpoint) { c.EnvRng = []byte("x") },
		"net rng":        func(c *BranchCheckpoint) { c.NetRng = nil },
		"explore rng":    func(c *BranchCheckpoint) { c.ExploreRng = []byte{1} },
		"batch rng":      func(c *BranchCheckpoint) { c.BatchRng = []byte{2} },
		"env state":      func(c *BranchCheckpoint) { c.Env = []byte("x") },
		"observation":    func(c *BranchCheckpoint) { c.Obs = []float64{1} },
	}
	for name, mutate := range cases {
		c := roundTripBranch(t, base)
		mutate(c)
		if _, err := ResumeBranching(context.Background(), &rotaryDials{}, cfg, c); err == nil {
			t.Errorf("%s: the run resumed from a changed checkpoint", name)
		}
	}
	var buf bytes.Buffer
	if err := base.Write(&buf); err != nil {
		t.Fatal(err)
	}
	raw := strings.Replace(buf.String(), `"version":1`, `"version":9`, 1)
	if _, err := ReadBranchCheckpoint(strings.NewReader(raw)); err == nil {
		t.Error("version 9 accepted")
	}
	if _, err := ReadBranchCheckpoint(strings.NewReader("{")); err == nil {
		t.Error("broken JSON accepted")
	}
}

// mustBranchNet returns a small network with the given sizes.
func mustBranchNet(t *testing.T, in, out int) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Inputs: in, Hidden: []int{4}, Outputs: out, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func newDials(t *testing.T) *envs.Dials {
	t.Helper()
	d, err := envs.NewDials()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, errors.New("disk full") }

// brokenDials fails where its fields say: in Snapshot, in Step after
// stepAfter steps, or in Reset from the resetFrom-th call on (zero for never).
type brokenDials struct {
	rotaryDials
	snapshot  bool
	stepAfter int
	resetFrom int
	steps     int
	resets    int
}

func (d *brokenDials) Snapshot() ([]byte, error) {
	if d.snapshot {
		return nil, errors.New("no snapshot today")
	}
	return d.rotaryDials.Snapshot()
}

func (d *brokenDials) Step(a []float64) (env.Step, error) {
	d.steps++
	if d.stepAfter > 0 && d.steps > d.stepAfter {
		return env.Step{}, errors.New("step failed")
	}
	return d.rotaryDials.Step(a)
}

func (d *brokenDials) Reset(rng *rand.Rand) ([]float64, error) {
	d.resets++
	if d.resetFrom > 0 && d.resets >= d.resetFrom {
		return nil, errors.New("reset failed")
	}
	return d.rotaryDials.Reset(rng)
}

func TestBranchingReportsFaults(t *testing.T) {
	_, cps := branchRun(t, &rotaryDials{}, smallBranching(9))
	if err := cps[0].Write(failingWriter{}); err == nil {
		t.Error("a failed write was not reported")
	}
	cfg := smallBranching(9)
	cfg.CheckpointEvery = 100
	cfg.OnBranchCheckpoint = func(*BranchCheckpoint) error { return nil }
	if _, err := TrainBranching(context.Background(), &brokenDials{snapshot: true}, cfg); err == nil || !strings.Contains(err.Error(), "snapshot") {
		t.Errorf("a failed snapshot: %v", err)
	}
	for name, e := range map[string]*brokenDials{
		"step":        {stepAfter: 50},
		"first reset": {resetFrom: 1},
		"later reset": {resetFrom: 3},
	} {
		if _, err := TrainBranching(context.Background(), e, smallBranching(9)); err == nil {
			t.Errorf("%s fault was not reported", name)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TrainBranching(ctx, &rotaryDials{}, smallBranching(9)); !errors.Is(err, context.Canceled) {
		t.Errorf("a cancelled run: %v", err)
	}
	// A resume without an environment snapshot whose Reset fails.
	c := roundTripBranch(t, cps[1])
	c.Env, c.Obs = nil, nil
	if _, err := ResumeBranching(context.Background(), &brokenDials{resetFrom: 1}, smallBranching(9), c); err == nil {
		t.Error("a failed reset on resume was not reported")
	}
}
