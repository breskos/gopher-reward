package td3

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

// smallTD3 is a short run on the pendulum: 400 steps.
func smallTD3(seed uint64) Config {
	return Config{
		TotalSteps: 400, Hidden: []int{16}, BufferSize: 300, BatchSize: 16, Warmup: 60,
		PolicyDelay: 2, Seed: seed,
	}
}

func tdPendulum(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func trainTD3(t *testing.T, cfg Config) (*Result, []*Checkpoint) {
	t.Helper()
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	res, err := Train(context.Background(), tdPendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

func roundTripTD3(t *testing.T, c *Checkpoint) *Checkpoint {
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

// requireSameTD3 fails unless the two results hold the same steps, updates,
// returns and policy outputs.
func requireSameTD3(t *testing.T, want, got *Result) {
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
	for _, x := range [][]float64{{1, 0, 0}, {0.3, -0.9, 0.5}} {
		a, err := want.Actor.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		b, err := got.Actor.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("policy output %d differs: %v and %v", i, a[i], b[i])
			}
		}
	}
}

// relabelLast adds a copy of the episode's last step with a bonus, the way a
// hindsight rule would add a transition.
func relabelLast(ep []transition.Transition) []transition.Transition {
	if len(ep) == 0 {
		return nil
	}
	last := ep[len(ep)-1]
	last.Reward += 1
	return []transition.Transition{last}
}

// TestTD3ResumeMatchesUninterruptedRun covers twin critics, one critic (DDPG),
// and relabelled transitions, which keep the episode's steps in the checkpoint.
func TestTD3ResumeMatchesUninterruptedRun(t *testing.T) {
	variants := map[string]func(*Config){
		"twin critics": func(c *Config) {},
		"DDPG":         func(c *Config) { c.DDPG = true },
		"relabel":      func(c *Config) { c.Relabel = relabelLast },
	}
	for name, mod := range variants {
		t.Run(name, func(t *testing.T) {
			cfg := smallTD3(3)
			mod(&cfg)
			full, cps := trainTD3(t, cfg)
			if len(cps) != 3 {
				t.Fatalf("%d checkpoints, want 3", len(cps))
			}
			for _, cp := range cps {
				if !cp.HasEnvState() {
					t.Fatal("the pendulum has a snapshot; the checkpoint must hold its state")
				}
				resume := cfg
				resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
				got, err := Resume(context.Background(), tdPendulum(t), resume, roundTripTD3(t, cp))
				if err != nil {
					t.Fatalf("resume from %d steps: %v", cp.Steps, err)
				}
				requireSameTD3(t, full, got)
			}
		})
	}
}

// TestTD3ResumeWithoutEnvironmentSnapshot continues with the networks and the
// replay log but starts a new episode when the environment cannot save itself.
func TestTD3ResumeWithoutEnvironmentSnapshot(t *testing.T) {
	cfg := smallTD3(4)
	cfg.CheckpointEvery = 100
	wrapped, err := env.ScaleObservation(tdPendulum(t))
	if err != nil {
		t.Fatal(err)
	}
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	if _, err := Train(context.Background(), wrapped, cfg); err != nil {
		t.Fatal(err)
	}
	if cps[0].HasEnvState() {
		t.Fatal("a scaled environment has no snapshot")
	}
	fresh, err := env.ScaleObservation(tdPendulum(t))
	if err != nil {
		t.Fatal(err)
	}
	resume := cfg
	resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
	res, err := Resume(context.Background(), fresh, resume, roundTripTD3(t, cps[1]))
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != cfg.TotalSteps {
		t.Fatalf("resumed run took %d steps, want %d", res.Steps, cfg.TotalSteps)
	}
}

func TestTD3CheckpointErrors(t *testing.T) {
	if _, err := Resume(context.Background(), tdPendulum(t), smallTD3(5), nil); err == nil {
		t.Error("a nil checkpoint gave no error")
	}
	bad := smallTD3(5)
	bad.CheckpointEvery = -1
	if _, err := Train(context.Background(), tdPendulum(t), bad); err == nil {
		t.Error("a negative CheckpointEvery gave no error")
	}
	bad = smallTD3(5)
	bad.CheckpointEvery = 100
	if _, err := Train(context.Background(), tdPendulum(t), bad); err == nil || !strings.Contains(err.Error(), "OnCheckpoint") {
		t.Errorf("CheckpointEvery without OnCheckpoint: %v", err)
	}
	stop := errors.New("disk full")
	stopping := smallTD3(5)
	stopping.CheckpointEvery = 100
	stopping.OnCheckpoint = func(*Checkpoint) error { return stop }
	if _, err := Train(context.Background(), tdPendulum(t), stopping); !errors.Is(err, stop) {
		t.Errorf("an OnCheckpoint error: got %v", err)
	}

	_, cps := trainTD3(t, smallTD3(5))
	ddpg := smallTD3(5)
	ddpg.DDPG = true
	if _, err := Resume(context.Background(), tdPendulum(t), ddpg, cps[0]); err == nil {
		t.Error("a twin-critic checkpoint resumed as DDPG")
	}
	other := smallTD3(5)
	other.BufferSize = 200
	if _, err := Resume(context.Background(), tdPendulum(t), other, cps[0]); err == nil {
		t.Error("a checkpoint resumed with another buffer size")
	}
	if _, err := ReadCheckpoint(strings.NewReader("{")); err == nil {
		t.Error("malformed JSON was read")
	}
	if _, err := ReadCheckpoint(strings.NewReader(`{"version":3}`)); err == nil {
		t.Error("another version was read")
	}
	if _, err := ReadCheckpoint(strings.NewReader(`{"version":1,"x":1}`)); err == nil {
		t.Error("an unknown field was read")
	}
}

// TestTD3CorruptCheckpointsAreRejected changes one field of a valid checkpoint at
// a time. Each change must be refused, when the file is read or when the run
// resumes.
func TestTD3CorruptCheckpointsAreRejected(t *testing.T) {
	_, cps := trainTD3(t, smallTD3(6))
	base := cps[0]
	cases := map[string]struct {
		mutate func(*Checkpoint)
		read   bool
		cfg    func(*Config)
	}{
		"negative steps":       {mutate: func(c *Checkpoint) { c.Steps = -1 }, read: true},
		"negative updates":     {mutate: func(c *Checkpoint) { c.Updates = -1 }, read: true},
		"negative policy":      {mutate: func(c *Checkpoint) { c.PolicyUpdates = -1 }, read: true},
		"no observation":       {mutate: func(c *Checkpoint) { c.Obs = nil }, read: true},
		"no policy":            {mutate: func(c *Checkpoint) { c.Actor = nil }, read: true},
		"no target policy":     {mutate: func(c *Checkpoint) { c.TargetActor = nil }, read: true},
		"no policy optimizer":  {mutate: func(c *Checkpoint) { c.ActorOpt = nil }, read: true},
		"no critics":           {mutate: func(c *Checkpoint) { c.Critics, c.TargetCritics, c.CriticOpts = nil, nil, nil }, read: true},
		"targets short":        {mutate: func(c *Checkpoint) { c.TargetCritics = c.TargetCritics[:1] }, read: true},
		"optimizers short":     {mutate: func(c *Checkpoint) { c.CriticOpts = c.CriticOpts[:1] }, read: true},
		"observation size":     {mutate: func(c *Checkpoint) { c.Obs = c.Obs[:1] }},
		"environment rng":      {mutate: func(c *Checkpoint) { c.EnvRng = []byte("x") }},
		"network rng":          {mutate: func(c *Checkpoint) { c.NetRng = []byte("x") }},
		"exploration rng":      {mutate: func(c *Checkpoint) { c.ExploreRng = []byte("x") }},
		"batch rng":            {mutate: func(c *Checkpoint) { c.BatchRng = []byte("x") }},
		"policy":               {mutate: func(c *Checkpoint) { c.Actor = []byte("x") }},
		"target policy":        {mutate: func(c *Checkpoint) { c.TargetActor = []byte("x") }},
		"policy optimizer":     {mutate: func(c *Checkpoint) { c.ActorOpt = []byte("x") }},
		"critic":               {mutate: func(c *Checkpoint) { c.Critics[0] = []byte("x") }},
		"target critic":        {mutate: func(c *Checkpoint) { c.TargetCritics[1] = []byte("x") }},
		"critic optimizer":     {mutate: func(c *Checkpoint) { c.CriticOpts[1] = []byte("x") }},
		"policy of other size": {mutate: func(c *Checkpoint) { c.Obs = append(c.Obs, 0) }},
		"critic count": {mutate: func(c *Checkpoint) {
			c.Critics = c.Critics[:1]
			c.TargetCritics = c.TargetCritics[:1]
			c.CriticOpts = c.CriticOpts[:1]
		}},
		"replay capacity":   {mutate: func(c *Checkpoint) { c.Buffer.Capacity = 0 }},
		"replay other size": {mutate: func(c *Checkpoint) { c.Buffer.Capacity = 299 }},
		"environment state": {mutate: func(c *Checkpoint) { c.Env = []byte("{") }},
		"DDPG critics":      {cfg: func(c *Config) { c.DDPG = true }},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c := roundTripTD3(t, base)
			if tc.mutate != nil {
				tc.mutate(c)
			}
			var buf bytes.Buffer
			if err := c.Write(&buf); err != nil {
				t.Fatal(err)
			}
			back, err := ReadCheckpoint(&buf)
			if tc.read {
				if err == nil {
					t.Fatal("the checkpoint was read")
				}
				return
			}
			if err != nil {
				t.Fatalf("the checkpoint could not be read: %v", err)
			}
			cfg := smallTD3(6)
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			if _, err := Resume(context.Background(), tdPendulum(t), cfg, back); err == nil {
				t.Fatal("the run resumed from the changed checkpoint")
			}
		})
	}
}
