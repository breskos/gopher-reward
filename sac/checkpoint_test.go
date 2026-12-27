package sac

import (
	"bytes"
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// smallSAC is a short run on the pendulum: 400 steps, a checkpoint every 100.
func smallSAC(seed uint64) Config {
	return Config{
		TotalSteps: 400, Hidden: []int{16}, BufferSize: 300, BatchSize: 16, Warmup: 60,
		Seed: seed,
	}
}

func pendulum(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func trainSAC(t *testing.T, cfg Config) (*Result, []*Checkpoint) {
	t.Helper()
	cfg.CheckpointEvery = 100
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		cps = append(cps, c)
		return nil
	}
	res, err := Train(context.Background(), pendulum(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

func roundTripSAC(t *testing.T, c *Checkpoint) *Checkpoint {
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

// requireSameSAC fails unless the two results hold the same steps, updates,
// returns, temperature and actor outputs.
func requireSameSAC(t *testing.T, want, got *Result) {
	t.Helper()
	if want.Steps != got.Steps || want.Updates != got.Updates {
		t.Fatalf("steps %d/%d and updates %d/%d", want.Steps, got.Steps, want.Updates, got.Updates)
	}
	if want.Alpha != got.Alpha {
		t.Fatalf("temperature %v and %v", want.Alpha, got.Alpha)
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
				t.Fatalf("actor output %d differs: %v and %v", i, a[i], b[i])
			}
		}
	}
}

// TestSACResumeMatchesUninterruptedRun covers the two-critic form with a learned
// and a fixed temperature, and the ensemble forms: quantile critics (TQC),
// CrossQ and REDQ.
func TestSACResumeMatchesUninterruptedRun(t *testing.T) {
	variants := map[string]func(*Config){
		"two critics":       func(c *Config) {},
		"fixed temperature": func(c *Config) { c.Alpha = 0.2 },
		"quantile critics":  func(c *Config) { c.Quantiles, c.Critics, c.Drop = 5, 2, 1 },
		"CrossQ":            func(c *Config) { c.CrossQ, c.Critics = true, 2 },
		"REDQ":              func(c *Config) { c.REDQ, c.Critics, c.UpdatesPerStep = true, 4, 2 },
	}
	for name, mod := range variants {
		t.Run(name, func(t *testing.T) {
			cfg := smallSAC(3)
			mod(&cfg)
			full, cps := trainSAC(t, cfg)
			if len(cps) != 3 {
				t.Fatalf("%d checkpoints, want 3", len(cps))
			}
			for _, cp := range cps {
				if !cp.HasEnvState() {
					t.Fatal("the pendulum has a snapshot; the checkpoint must hold its state")
				}
				resumeCfg := cfg
				resumeCfg.CheckpointEvery = 0
				got, err := Resume(context.Background(), pendulum(t), resumeCfg, roundTripSAC(t, cp))
				if err != nil {
					t.Fatalf("resume from %d steps: %v", cp.Steps, err)
				}
				requireSameSAC(t, full, got)
			}
		})
	}
}

// TestSACResumeWithoutEnvironmentSnapshot continues with the networks and the
// replay log but starts a new episode when the environment cannot save itself.
func TestSACResumeWithoutEnvironmentSnapshot(t *testing.T) {
	cfg := smallSAC(4)
	cfg.CheckpointEvery = 100
	wrapped, err := env.ScaleObservation(pendulum(t))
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
	fresh, err := env.ScaleObservation(pendulum(t))
	if err != nil {
		t.Fatal(err)
	}
	resumeCfg := cfg
	resumeCfg.CheckpointEvery = 0
	res, err := Resume(context.Background(), fresh, resumeCfg, roundTripSAC(t, cps[1]))
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != cfg.TotalSteps {
		t.Fatalf("resumed run took %d steps, want %d", res.Steps, cfg.TotalSteps)
	}
}

func TestSACCheckpointErrors(t *testing.T) {
	if _, err := Resume(context.Background(), pendulum(t), smallSAC(5), nil); err == nil {
		t.Error("a nil checkpoint gave no error")
	}
	bad := smallSAC(5)
	bad.CheckpointEvery = -1
	if _, err := Train(context.Background(), pendulum(t), bad); err == nil {
		t.Error("a negative CheckpointEvery gave no error")
	}
	bad = smallSAC(5)
	bad.CheckpointEvery = 100
	bad.OnCheckpoint = nil
	if _, err := Train(context.Background(), pendulum(t), bad); err == nil || !strings.Contains(err.Error(), "OnCheckpoint") {
		t.Errorf("CheckpointEvery without OnCheckpoint: %v", err)
	}
	stop := errors.New("disk full")
	stopping := smallSAC(5)
	stopping.CheckpointEvery = 100
	stopping.OnCheckpoint = func(*Checkpoint) error { return stop }
	if _, err := Train(context.Background(), pendulum(t), stopping); !errors.Is(err, stop) {
		t.Errorf("an OnCheckpoint error: got %v", err)
	}

	_, cps := trainSAC(t, smallSAC(5))
	ens := smallSAC(5)
	ens.Quantiles, ens.Critics = 3, 2
	if _, err := Resume(context.Background(), pendulum(t), ens, cps[0]); err == nil {
		t.Error("a two-critic checkpoint resumed with quantile critics")
	}
	other := smallSAC(5)
	other.BufferSize = 200
	if _, err := Resume(context.Background(), pendulum(t), other, cps[0]); err == nil {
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

func TestSACCorruptNetworkIsRejected(t *testing.T) {
	_, cps := trainSAC(t, smallSAC(6))
	cp := roundTripSAC(t, cps[0])
	cp.Critics[0] = []byte("not a network")
	if _, err := Resume(context.Background(), pendulum(t), smallSAC(6), cp); err == nil {
		t.Fatal("a corrupt critic resumed without error")
	}
}

// TestSACCorruptCheckpointsAreRejected changes one field of a valid checkpoint at
// a time. Each change must be refused: when the file is read, or when the run
// resumes. The error may then not name the field, but no change may pass.
func TestSACCorruptCheckpointsAreRejected(t *testing.T) {
	_, cps := trainSAC(t, smallSAC(10))
	base := cps[0]
	cases := map[string]struct {
		cfg    func(*Config)
		mutate func(*Checkpoint)
		read   bool // refused when the file is read, not when the run resumes
	}{
		"negative steps":      {mutate: func(c *Checkpoint) { c.Steps = -1 }, read: true},
		"negative updates":    {mutate: func(c *Checkpoint) { c.Updates = -1 }, read: true},
		"no observation":      {mutate: func(c *Checkpoint) { c.Obs = nil }, read: true},
		"no actor":            {mutate: func(c *Checkpoint) { c.Actor = nil }, read: true},
		"no actor optimizer":  {mutate: func(c *Checkpoint) { c.ActorOpt = nil }, read: true},
		"no critics":          {mutate: func(c *Checkpoint) { c.Critics, c.CriticOpts = nil, nil }, read: true},
		"optimizers short":    {mutate: func(c *Checkpoint) { c.CriticOpts = c.CriticOpts[:1] }, read: true},
		"targets short":       {mutate: func(c *Checkpoint) { c.Targets = c.Targets[:1] }, read: true},
		"negative variance":   {mutate: func(c *Checkpoint) { c.AlphaVariance = -1 }, read: true},
		"negative alpha step": {mutate: func(c *Checkpoint) { c.AlphaStep = -1 }, read: true},
		"observation size":    {mutate: func(c *Checkpoint) { c.Obs = c.Obs[:1] }},
		"warm-up size":        {mutate: func(c *Checkpoint) { c.WarmPrev = nil }},
		"environment rng":     {mutate: func(c *Checkpoint) { c.EnvRng = []byte("x") }},
		"network rng":         {mutate: func(c *Checkpoint) { c.NetRng = []byte("x") }},
		"exploration rng":     {mutate: func(c *Checkpoint) { c.ExploreRng = []byte("x") }},
		"batch rng":           {mutate: func(c *Checkpoint) { c.BatchRng = []byte("x") }},
		"actor":               {mutate: func(c *Checkpoint) { c.Actor = []byte("x") }},
		"actor optimizer":     {mutate: func(c *Checkpoint) { c.ActorOpt = []byte("x") }},
		"critic":              {mutate: func(c *Checkpoint) { c.Critics[0] = []byte("x") }},
		"critic optimizer":    {mutate: func(c *Checkpoint) { c.CriticOpts[1] = []byte("x") }},
		"target":              {mutate: func(c *Checkpoint) { c.Targets[0] = []byte("x") }},
		"replay capacity":     {mutate: func(c *Checkpoint) { c.Buffer.Capacity = 0 }},
		"replay other size":   {mutate: func(c *Checkpoint) { c.Buffer.Capacity = 299 }},
		"environment state":   {mutate: func(c *Checkpoint) { c.Env = []byte("{") }},
		"three critics": {mutate: func(c *Checkpoint) {
			c.Critics = append(c.Critics, c.Critics[0])
			c.CriticOpts = append(c.CriticOpts, c.CriticOpts[0])
			c.Targets = append(c.Targets, c.Targets[0])
		}},
		"ensemble critics": {
			cfg: func(c *Config) { c.Quantiles, c.Critics = 3, 2 },
			mutate: func(c *Checkpoint) {
				c.Ensemble = true
				c.Critics, c.CriticOpts, c.Targets = c.Critics[:1], c.CriticOpts[:1], c.Targets[:1]
			},
		},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c := roundTripSAC(t, base)
			tc.mutate(c)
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
			cfg := smallSAC(10)
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			if _, err := Resume(context.Background(), pendulum(t), cfg, back); err == nil {
				t.Fatal("the run resumed from the changed checkpoint")
			}
		})
	}
}

// TestSACEnsembleCheckpointRejectsOtherForm resumes a quantile checkpoint with
// CrossQ, whose critics give one value and not one per quantile; the shapes are
// checked, so the run is refused.
func TestSACEnsembleCheckpointRejectsOtherForm(t *testing.T) {
	cfg := smallSAC(11)
	cfg.Quantiles, cfg.Critics = 3, 2
	_, cps := trainSAC(t, cfg)
	cross := smallSAC(11)
	cross.CrossQ, cross.Critics = true, 2
	cross.CheckpointEvery = 0
	if _, err := Resume(context.Background(), pendulum(t), cross, cps[0]); err == nil || !strings.Contains(err.Error(), "critic takes") {
		t.Errorf("quantile checkpoint with CrossQ: %v", err)
	}
}
