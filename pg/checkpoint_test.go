package pg

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// smallConfig is a short run: 16 updates of 128 steps, small networks.
func smallConfig(m Method, seed uint64) Config {
	return Config{
		Method: m, TotalSteps: 2048, Rollout: 128, Hidden: []int{16},
		Epochs: 2, MiniBatch: 32, Seed: seed,
	}
}

// trainWithCheckpoints runs Train and returns the result and the checkpoints,
// one every `every` updates.
func trainWithCheckpoints(t *testing.T, e env.Env, cfg Config, every int) (*Result, []*Checkpoint) {
	t.Helper()
	var cps []*Checkpoint
	cfg.CheckpointEvery = every
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	res, err := Train(context.Background(), e, cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

// roundTrip writes a checkpoint and reads it back, as a saved run would.
func roundTrip(t *testing.T, c *Checkpoint) *Checkpoint {
	t.Helper()
	var buf bytes.Buffer
	if err := c.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadCheckpoint(&buf)
	if err != nil {
		t.Fatal(err)
	}
	return back
}

// requireSameRun fails unless the two results hold the same steps, returns and
// networks, bit for bit.
func requireSameRun(t *testing.T, want, got *Result, inputs [][]float64) {
	t.Helper()
	if want.Steps != got.Steps {
		t.Fatalf("steps: want %d, got %d", want.Steps, got.Steps)
	}
	if len(want.Returns) != len(got.Returns) {
		t.Fatalf("episodes: want %d, got %d", len(want.Returns), len(got.Returns))
	}
	for i := range want.Returns {
		if want.Returns[i] != got.Returns[i] {
			t.Fatalf("return %d: want %v, got %v", i, want.Returns[i], got.Returns[i])
		}
	}
	for _, x := range inputs {
		requireSameOutput(t, "actor", want.Actor, got.Actor, x)
		requireSameOutput(t, "critic", want.Critic, got.Critic, x)
	}
}

func requireSameOutput(t *testing.T, name string, a, b *nn.Network, x []float64) {
	t.Helper()
	pa, err := a.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	pb, err := b.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range pa {
		if pa[i] != pb[i] {
			t.Fatalf("%s output %d differs: %v and %v", name, i, pa[i], pb[i])
		}
	}
}

var cartPoleInputs = [][]float64{
	{0, 0, 0, 0},
	{0.1, -0.2, 0.05, 0.3},
	{-0.04, 0.5, -0.1, -0.6},
}

// TestResumeMatchesUninterruptedRun is the main property: a run resumed from any
// checkpoint, after a save and a load, ends where the uninterrupted run ends.
func TestResumeMatchesUninterruptedRun(t *testing.T) {
	for _, m := range []Method{PPO, A2C, TRPO} {
		t.Run(m.String(), func(t *testing.T) {
			cfg := smallConfig(m, 7)
			e1, err := envs.NewCartPole(nil)
			if err != nil {
				t.Fatal(err)
			}
			full, cps := trainWithCheckpoints(t, e1, cfg, 4)
			if len(cps) == 0 {
				t.Fatal("no checkpoints were taken")
			}
			for _, cp := range cps {
				if !cp.HasEnvState() {
					t.Fatalf("checkpoint at update %d has no environment state; cart-pole has a snapshot", cp.Updates())
				}
				e2, err := envs.NewCartPole(nil)
				if err != nil {
					t.Fatal(err)
				}
				got, err := Resume(context.Background(), e2, cfg, roundTrip(t, cp), nil)
				if err != nil {
					t.Fatalf("resume from update %d: %v", cp.Updates(), err)
				}
				requireSameRun(t, full, got, cartPoleInputs)
			}
		})
	}
}

// TestResumeCountsUpdatesAcrossTheResume checks that progress reports continue
// the update index instead of restarting it.
func TestResumeCountsUpdatesAcrossTheResume(t *testing.T) {
	cfg := smallConfig(PPO, 3)
	e1, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e1, cfg, 4)
	cp := cps[1] // after update 8
	if cp.Updates() != 8 {
		t.Fatalf("checkpoint at update %d, want 8", cp.Updates())
	}
	if cp.Steps() != 8*128 {
		t.Fatalf("checkpoint at %d steps, want %d", cp.Steps(), 8*128)
	}
	e2, _ := envs.NewCartPole(nil)
	var indexes []int
	_, err := Resume(context.Background(), e2, cfg, cp, func(it Iteration) {
		indexes = append(indexes, it.Index)
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(indexes) != 8 || indexes[0] != 9 || indexes[len(indexes)-1] != 16 {
		t.Fatalf("progress indexes %v, want 9 to 16", indexes)
	}
}

// TestResumeWithoutEnvironmentSnapshot continues the run from the networks and
// the counters, with a new episode, when the environment cannot save its state.
func TestResumeWithoutEnvironmentSnapshot(t *testing.T) {
	cfg := smallConfig(PPO, 5)
	plain, _ := envs.NewCartPole(nil)
	scaled, err := env.ScaleObservation(plain)
	if err != nil {
		t.Fatal(err)
	}
	_, cps := trainWithCheckpoints(t, scaled, cfg, 4)
	cp := cps[0]
	if cp.HasEnvState() {
		t.Fatal("a scaled environment has no snapshot, the checkpoint must not hold its state")
	}
	fresh, _ := env.ScaleObservation(mustCartPole(t))
	res, err := Resume(context.Background(), fresh, cfg, roundTrip(t, cp), nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != cfg.TotalSteps {
		t.Fatalf("resumed run took %d steps, want %d", res.Steps, cfg.TotalSteps)
	}
}

// TestResumeContinuousActions runs the Gaussian policy of a Box action space
// from a checkpoint; Pendulum has no snapshot, so only the run is checked.
func TestResumeContinuousActions(t *testing.T) {
	cfg := smallConfig(PPO, 9)
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	_, cps := trainWithCheckpoints(t, p, cfg, 8)
	p2, _ := envs.NewPendulum(nil)
	res, err := Resume(context.Background(), p2, cfg, roundTrip(t, cps[0]), nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != cfg.TotalSteps {
		t.Fatalf("resumed run took %d steps, want %d", res.Steps, cfg.TotalSteps)
	}
}

// TestResumeAtTheEndReturnsTheNetworks resumes from the last checkpoint, which
// is at the end of the run: nothing more is trained.
func TestResumeAtTheEndReturnsTheNetworks(t *testing.T) {
	cfg := smallConfig(PPO, 4)
	e1, _ := envs.NewCartPole(nil)
	full, cps := trainWithCheckpoints(t, e1, cfg, 16)
	last := cps[len(cps)-1]
	e2, _ := envs.NewCartPole(nil)
	got, err := Resume(context.Background(), e2, cfg, last, nil)
	if err != nil {
		t.Fatal(err)
	}
	requireSameRun(t, full, got, cartPoleInputs)
}

func TestTrainCheckpointOptionsAreChecked(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	cfg := smallConfig(PPO, 1)

	cfg.CheckpointEvery = -1
	if _, err := Train(context.Background(), e, cfg, nil); err == nil {
		t.Error("a negative CheckpointEvery gave no error")
	}
	cfg.CheckpointEvery = 2
	cfg.OnCheckpoint = nil
	if _, err := Train(context.Background(), e, cfg, nil); err == nil || !strings.Contains(err.Error(), "OnCheckpoint") {
		t.Errorf("CheckpointEvery without OnCheckpoint: got %v", err)
	}
}

// TestCheckpointErrorStopsTheRun returns the error of OnCheckpoint from Train.
func TestCheckpointErrorStopsTheRun(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	cfg := smallConfig(PPO, 2)
	stop := errors.New("disk full")
	cfg.CheckpointEvery = 2
	cfg.OnCheckpoint = func(*Checkpoint) error { return stop }
	res, err := Train(context.Background(), e, cfg, nil)
	if !errors.Is(err, stop) {
		t.Fatalf("got %v, want the error of OnCheckpoint", err)
	}
	if res == nil || res.Steps != 2*128 {
		t.Fatalf("the run should stop after the first checkpoint, got %+v", res)
	}
}

func TestResumeRejectsMismatches(t *testing.T) {
	cfg := smallConfig(PPO, 6)
	e1, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e1, cfg, 8)
	cp := cps[0]
	ctx := context.Background()

	if _, err := Resume(ctx, mustCartPole(t), cfg, nil, nil); err == nil {
		t.Error("a nil checkpoint gave no error")
	}
	wrongMethod := cfg
	wrongMethod.Method = A2C
	if _, err := Resume(ctx, mustCartPole(t), wrongMethod, cp, nil); err == nil || !strings.Contains(err.Error(), "taken with") {
		t.Errorf("a different method: got %v", err)
	}
	pend, _ := envs.NewPendulum(nil)
	if _, err := Resume(ctx, pend, cfg, cp, nil); err == nil {
		t.Error("a discrete checkpoint resumed in a Box action space")
	}
	mc, _ := envs.NewMountainCar(nil)
	if _, err := Resume(ctx, mc, cfg, cp, nil); err == nil {
		t.Error("a checkpoint with two actions resumed in an environment with three")
	}
	if _, err := Resume(ctx, mustCartPole(t), Config{Method: PPO}, cp, nil); err == nil {
		t.Error("a config without a total number of steps gave no error")
	}
}

// TestResumeRejectsCorruptState corrupts one part of a checkpoint at a time; the
// resume reports the part and does not train.
func TestResumeRejectsCorruptState(t *testing.T) {
	cfg := smallConfig(PPO, 8)
	e1, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e1, cfg, 8)
	base := encodeFile(t, cps[0])

	cases := map[string]func(f *checkpointFile){
		"actor network":    func(f *checkpointFile) { f.Actor = []byte("not a network") },
		"critic network":   func(f *checkpointFile) { f.Critic = []byte("not a network") },
		"actor optimizer":  func(f *checkpointFile) { f.ActorOpt = []byte("not an optimizer") },
		"critic optimizer": func(f *checkpointFile) { f.CriticOpt = []byte("not an optimizer") },
		"environment rng":  func(f *checkpointFile) { f.EnvRng = []byte{1, 2, 3} },
		"network rng":      func(f *checkpointFile) { f.NetRng = []byte{1, 2, 3} },
		"batch rng":        func(f *checkpointFile) { f.BatchRng = []byte{1, 2, 3} },
		"environment state": func(f *checkpointFile) {
			f.EnvState = []byte(`{"state":"broken"}`)
		},
		"observation size": func(f *checkpointFile) { f.Obs = append(f.Obs, 0) },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			cp := decodeFile(t, base, mutate)
			if _, err := Resume(context.Background(), mustCartPole(t), cfg, cp, nil); err == nil {
				t.Fatalf("a corrupt %s resumed without error", name)
			}
		})
	}
}

// TestResumeWithEnvironmentStateButNoSnapshot refuses a checkpoint that holds an
// environment state when the environment cannot restore one.
func TestResumeWithEnvironmentStateButNoSnapshot(t *testing.T) {
	cfg := smallConfig(PPO, 8)
	e1, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e1, cfg, 8)
	scaled, _ := env.ScaleObservation(mustCartPole(t))
	_, err := Resume(context.Background(), scaled, cfg, cps[0], nil)
	if !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("got %v, want an error wrapping ErrUnsupported", err)
	}
}

func TestReadCheckpointRejectsBadFiles(t *testing.T) {
	cfg := smallConfig(PPO, 10)
	e1, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e1, cfg, 8)
	base := encodeFile(t, cps[0])

	cases := map[string]func(f *checkpointFile){
		"version":            func(f *checkpointFile) { f.Version = 2 },
		"method":             func(f *checkpointFile) { f.Method = 0 },
		"no action space":    func(f *checkpointFile) { f.Actions, f.Dim = 0, 0 },
		"two action spaces":  func(f *checkpointFile) { f.Dim = 1 },
		"negative actions":   func(f *checkpointFile) { f.Actions = -1 },
		"negative dim":       func(f *checkpointFile) { f.Dim = -1; f.Actions = 0 },
		"negative steps":     func(f *checkpointFile) { f.Steps = -1 },
		"negative updates":   func(f *checkpointFile) { f.Update = -1 },
		"no observation":     func(f *checkpointFile) { f.Obs = nil },
		"value deviation":    func(f *checkpointFile) { f.ValueStd = 0 },
		"no actor":           func(f *checkpointFile) { f.Actor = nil },
		"no critic":          func(f *checkpointFile) { f.Critic = nil },
		"no actor optimizer": func(f *checkpointFile) { f.ActorOpt = nil },
		"no environment rng": func(f *checkpointFile) { f.EnvRng = nil },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			data, err := json.Marshal(mutateFile(t, base, mutate))
			if err != nil {
				t.Fatal(err)
			}
			if _, err := ReadCheckpoint(bytes.NewReader(data)); err == nil {
				t.Fatalf("%s: read without error", name)
			}
		})
	}
	if _, err := ReadCheckpoint(strings.NewReader("not json")); err == nil {
		t.Error("malformed JSON was read")
	}
	if _, err := ReadCheckpoint(strings.NewReader(`{"version":1,"surprise":true}`)); err == nil {
		t.Error("an unknown field was read")
	}
}

func TestCheckpointMethodAndSizesAreStored(t *testing.T) {
	e, _ := envs.NewCartPole(nil)
	_, cps := trainWithCheckpoints(t, e, smallConfig(TRPO, 11), 8)
	cp := roundTrip(t, cps[0])
	if cp.Updates() != 8 || cp.Steps() != 8*128 || !cp.HasEnvState() {
		t.Fatalf("round trip lost a field: updates %d, steps %d, env state %v", cp.Updates(), cp.Steps(), cp.HasEnvState())
	}
	if cp.method != TRPO || cp.actions != 2 || cp.dim != 0 {
		t.Fatalf("round trip lost the method or the action space: %v, %d, %d", cp.method, cp.actions, cp.dim)
	}
}

func mustCartPole(t *testing.T) *envs.CartPole {
	t.Helper()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// encodeFile returns the stored form of a checkpoint.
func encodeFile(t *testing.T, c *Checkpoint) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := c.Write(&buf); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// mutateFile decodes a stored checkpoint, applies the mutation and returns the
// changed form, ready to be encoded again.
func mutateFile(t *testing.T, base []byte, mutate func(*checkpointFile)) checkpointFile {
	t.Helper()
	var f checkpointFile
	if err := json.Unmarshal(base, &f); err != nil {
		t.Fatal(err)
	}
	mutate(&f)
	return f
}

// decodeFile returns a checkpoint read from base with the mutation applied; it
// fails the test when the mutated file cannot be read at all, because the
// corrupt parts are meant to pass the file check and fail the resume.
func decodeFile(t *testing.T, base []byte, mutate func(*checkpointFile)) *Checkpoint {
	t.Helper()
	data, err := json.Marshal(mutateFile(t, base, mutate))
	if err != nil {
		t.Fatal(err)
	}
	cp, err := ReadCheckpoint(bytes.NewReader(data))
	if err != nil {
		t.Fatalf("the file check rejected a file meant for the resume: %v", err)
	}
	return cp
}
