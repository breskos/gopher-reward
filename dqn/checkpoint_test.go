package dqn

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// smallDQN is a short run on cart-pole: 600 steps, a checkpoint every 100.
func smallDQN(seed uint64) Config {
	return Config{
		TotalSteps: 600, Hidden: []int{16}, BufferSize: 500, BatchSize: 16, Warmup: 50,
		TargetEvery: 20, LearningRate: 1e-3, Seed: seed, EpsilonSteps: 300,
	}
}

// trainDQN runs Train on a fresh cart-pole and returns the result and the
// checkpoints, one every CheckpointEvery steps.
func trainDQN(t *testing.T, cfg Config) (*Result, []*Checkpoint) {
	t.Helper()
	cfg.CheckpointEvery = 100
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

// requireSameDQN fails unless the two results hold the same steps, updates,
// returns and Q-network outputs.
func requireSameDQN(t *testing.T, want, got *Result) {
	t.Helper()
	if want.Steps != got.Steps || want.Updates != got.Updates {
		t.Fatalf("steps %d/%d and updates %d/%d", want.Steps, got.Steps, want.Updates, got.Updates)
	}
	if len(want.Returns) != len(got.Returns) {
		t.Fatalf("episodes %d and %d", len(want.Returns), len(got.Returns))
	}
	for i := range want.Returns {
		if want.Returns[i] != got.Returns[i] {
			t.Fatalf("return %d: %v and %v", i, want.Returns[i], got.Returns[i])
		}
	}
	for _, x := range [][]float64{{0, 0, 0, 0}, {0.1, -0.2, 0.05, 0.3}} {
		a, err := want.values().Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		b, err := got.values().Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("Q output %d differs: %v and %v", i, a[i], b[i])
			}
		}
	}
}

// roundTripDQN writes and reads a checkpoint, as a saved run would.
func roundTripDQN(t *testing.T, c *Checkpoint) *Checkpoint {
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

// TestDQNResumeMatchesUninterruptedRun resumes from every checkpoint of runs
// with the main options of the learner: plain, prioritized replay, noisy and
// dueling networks with quantiles, double Q-learning and n-step returns.
func TestDQNResumeMatchesUninterruptedRun(t *testing.T) {
	variants := map[string]func(*Config){
		"plain":           func(c *Config) {},
		"prioritized":     func(c *Config) { c.Prioritized, c.PriorityAlpha = true, 0.6 },
		"noisy-dueling":   func(c *Config) { c.Noisy, c.NoisySigma, c.Dueling, c.Quantiles = true, 0.5, true, 4 },
		"double-n-step":   func(c *Config) { c.Double, c.NSteps = true, 3 },
		"prioritized-all": func(c *Config) { c.Prioritized, c.PriorityAlpha, c.Dueling, c.Quantiles = true, 0.6, true, 3 },
		"keep-best": func(c *Config) {
			c.KeepBest, c.CheckEvery, c.CheckEpisodes = true, 200, 2
			c.CheckEnv = func() env.Env { return mustCart(t) }
		},
	}
	for name, mod := range variants {
		t.Run(name, func(t *testing.T) {
			cfg := smallDQN(5)
			mod(&cfg)
			full, cps := trainDQN(t, cfg)
			if len(cps) != 5 {
				t.Fatalf("%d checkpoints, want 5", len(cps))
			}
			for _, cp := range cps {
				if !cp.HasEnvState() {
					t.Fatal("cart-pole has a snapshot; the checkpoint must hold its state")
				}
				e, err := envs.NewCartPole(nil)
				if err != nil {
					t.Fatal(err)
				}
				resumeCfg := cfg
				resumeCfg.CheckpointEvery = 0 // the resumed run writes no checkpoints here
				got, err := Resume(context.Background(), e, resumeCfg, roundTripDQN(t, cp))
				if err != nil {
					t.Fatalf("resume from %d steps: %v", cp.Steps, err)
				}
				requireSameDQN(t, full, got)
			}
		})
	}
}

// TestDQNResumeWithoutEnvironmentSnapshot continues with the learner and the
// replay buffer but starts a new episode when the environment cannot save itself.
func TestDQNResumeWithoutEnvironmentSnapshot(t *testing.T) {
	cfg := smallDQN(6)
	cfg.CheckpointEvery = 100
	plain, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	scaled, err := scaledEnv(plain)
	if err != nil {
		t.Fatal(err)
	}
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	if _, err := Train(context.Background(), scaled, cfg); err != nil {
		t.Fatal(err)
	}
	if cps[0].HasEnvState() {
		t.Fatal("a scaled environment has no snapshot; its checkpoint must not hold a state")
	}
	fresh, err := scaledEnv(mustCart(t))
	if err != nil {
		t.Fatal(err)
	}
	resumeCfg := cfg
	resumeCfg.CheckpointEvery = 0
	res, err := Resume(context.Background(), fresh, resumeCfg, roundTripDQN(t, cps[1]))
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != cfg.TotalSteps {
		t.Fatalf("resumed run took %d steps, want %d", res.Steps, cfg.TotalSteps)
	}
}

func TestDQNCheckpointErrors(t *testing.T) {
	cfg := smallDQN(7)
	if _, err := Resume(context.Background(), mustCart(t), cfg, nil); err == nil {
		t.Error("a nil checkpoint gave no error")
	}
	bad := smallDQN(7)
	bad.CheckpointEvery = -1
	if _, err := Train(context.Background(), mustCart(t), bad); err == nil {
		t.Error("a negative CheckpointEvery gave no error")
	}
	bad = smallDQN(7)
	bad.CheckpointEvery = 100
	bad.OnCheckpoint = nil
	if _, err := Train(context.Background(), mustCart(t), bad); err == nil || !strings.Contains(err.Error(), "OnCheckpoint") {
		t.Errorf("CheckpointEvery without OnCheckpoint: %v", err)
	}

	stop := errors.New("disk full")
	stopping := smallDQN(7)
	stopping.CheckpointEvery = 100
	stopping.OnCheckpoint = func(*Checkpoint) error { return stop }
	if _, err := Train(context.Background(), mustCart(t), stopping); !errors.Is(err, stop) {
		t.Errorf("an OnCheckpoint error: got %v", err)
	}

	_, cps := trainDQN(t, smallDQN(7))
	noisy := smallDQN(7)
	noisy.Noisy = true
	if _, err := Resume(context.Background(), mustCart(t), noisy, cps[0]); err == nil {
		t.Error("a plain checkpoint resumed with noisy networks")
	}
	prio := smallDQN(7)
	prio.Prioritized = true
	if _, err := Resume(context.Background(), mustCart(t), prio, cps[0]); err == nil {
		t.Error("a log checkpoint resumed with prioritized replay")
	}
	other := smallDQN(7)
	other.BufferSize = 400
	if _, err := Resume(context.Background(), mustCart(t), other, cps[0]); err == nil {
		t.Error("a checkpoint resumed with another buffer size")
	}
	if _, err := ReadCheckpoint(strings.NewReader("{")); err == nil {
		t.Error("malformed JSON was read")
	}
	if _, err := ReadCheckpoint(strings.NewReader(`{"version":9}`)); err == nil {
		t.Error("another version was read")
	}
	if _, err := ReadCheckpoint(strings.NewReader(`{"version":1,"surprise":1}`)); err == nil {
		t.Error("an unknown field was read")
	}
}

func TestDQNCheckpointCorruptNetworkIsRejected(t *testing.T) {
	_, cps := trainDQN(t, smallDQN(8))
	cp := roundTripDQN(t, cps[0])
	cp.Q.Q = []byte("not a network")
	if _, err := Resume(context.Background(), mustCart(t), smallDQN(8), cp); err == nil {
		t.Fatal("a corrupt network resumed without error")
	}
}

func TestDQNSaveRejectsUnknownLearner(t *testing.T) {
	if _, err := saveLearner(fakeLearner{}); err == nil {
		t.Error("an unknown learner type was saved")
	}
	if _, err := restoreLearner(smallDQN(1), 4, 2, learnerState{Kind: "weird"}); err == nil {
		t.Error("an unknown learner kind was restored")
	}
	if _, err := restoreLearner(smallDQN(1), 4, 2, learnerState{Kind: "net"}); err == nil {
		t.Error("a network learner state for a plain config was restored")
	}
}

// mustCart returns a fresh cart-pole.
func mustCart(t *testing.T) env.Env {
	t.Helper()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

// scaledEnv scales the observations of e to [-1, 1]; a wrapper has no snapshot.
func scaledEnv(e env.Env) (env.Env, error) {
	return env.ScaleObservation(e)
}

// fakeLearner is a learner the checkpoint does not know.
type fakeLearner struct{ learner }
