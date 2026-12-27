package ars

import (
	"bytes"
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/formattest"
)

func checkpointConfig(hidden []int) Config {
	return Config{Iterations: 6, Directions: 4, Top: 2, Hidden: hidden, MaxEpisodeSteps: 30, Seed: 11}
}

// trainWithCheckpoints runs cfg on two workers and returns the result and the
// checkpoints after a write and a read.
func trainWithCheckpoints(t *testing.T, workers []env.Env, cfg Config, every int) (*Result, []*Checkpoint) {
	t.Helper()
	var cps []*Checkpoint
	cfg.CheckpointEvery = every
	cfg.OnCheckpoint = func(c *Checkpoint) error {
		var buf bytes.Buffer
		if err := c.Write(&buf); err != nil {
			return err
		}
		back, err := ReadCheckpoint(&buf)
		if err != nil {
			return err
		}
		cps = append(cps, back)
		return nil
	}
	res, err := Train(context.Background(), workers, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

func requireSameResult(t *testing.T, want, got *Result) {
	t.Helper()
	if got.Steps != want.Steps {
		t.Fatalf("steps %d, want %d", got.Steps, want.Steps)
	}
	a, b := params(want.Actor), params(got.Actor)
	for j := range a {
		if math.Float64bits(a[j]) != math.Float64bits(b[j]) {
			t.Fatalf("parameter %d is %v, want %v", j, b[j], a[j])
		}
	}
	for j := range want.Mean {
		if want.Mean[j] != got.Mean[j] || want.Std[j] != got.Std[j] {
			t.Fatalf("normalization %d differs", j)
		}
	}
}

// A run resumed from any of its checkpoints, after a write and a read, ends
// with the same policy, statistics and steps as the uninterrupted run, bit for
// bit, for a linear policy on cart-pole and a hidden layer on the pendulum, and
// with a different number of workers.
func TestResumeMatchesUninterruptedRun(t *testing.T) {
	for _, tc := range []struct {
		name    string
		workers func(int) []env.Env
		hidden  []int
	}{
		{"linear cart-pole", func(n int) []env.Env { return cartPoles(t, n) }, nil},
		{"hidden pendulum", func(n int) []env.Env { return pendulums(t, n) }, []int{4}},
	} {
		cfg := checkpointConfig(tc.hidden)
		full, cps := trainWithCheckpoints(t, tc.workers(2), cfg, 2)
		if len(cps) != 3 {
			t.Fatalf("%s: %d checkpoints, want 3", tc.name, len(cps))
		}
		for _, cp := range cps {
			got, err := Resume(context.Background(), tc.workers(3), cfg, cp)
			if err != nil {
				t.Fatalf("%s: resume after update %d: %v", tc.name, cp.Iterations, err)
			}
			requireSameResult(t, full, got)
		}
	}
}

func TestCheckpointConfigErrors(t *testing.T) {
	ctx := context.Background()
	for name, cfg := range map[string]Config{
		"negative": {CheckpointEvery: -1},
		"no sink":  {CheckpointEvery: 1},
	} {
		if _, err := Train(ctx, cartPoles(t, 1), cfg); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: error %v, want ErrConfig", name, err)
		}
	}
	if _, err := Resume(ctx, cartPoles(t, 1), Config{}, nil); err == nil {
		t.Error("a resume without a checkpoint was accepted")
	}
	stop := errors.New("stop")
	cfg := checkpointConfig(nil)
	cfg.CheckpointEvery, cfg.OnCheckpoint = 1, func(*Checkpoint) error { return stop }
	if _, err := Train(ctx, cartPoles(t, 1), cfg); !errors.Is(err, stop) {
		t.Errorf("the error of OnCheckpoint was not returned: %v", err)
	}
}

func TestCorruptCheckpointsAreRejected(t *testing.T) {
	cfg := checkpointConfig([]int{4})
	_, cps := trainWithCheckpoints(t, pendulums(t, 1), cfg, 3)
	good := cps[0]
	clone := func() *Checkpoint {
		c := *good
		c.Sum = append([]float64(nil), good.Sum...)
		c.SumSq = append([]float64(nil), good.SumSq...)
		return &c
	}
	for name, change := range map[string]func(*Checkpoint){
		"no updates":         func(c *Checkpoint) { c.Iterations = 0 },
		"negative steps":     func(c *Checkpoint) { c.Steps = -1 },
		"no statistics":      func(c *Checkpoint) { c.Sum, c.SumSq = nil, nil },
		"uneven statistics":  func(c *Checkpoint) { c.SumSq = c.SumSq[1:] },
		"negative count":     func(c *Checkpoint) { c.Count = -1 },
		"not finite sum":     func(c *Checkpoint) { c.Sum[0] = math.NaN() },
		"negative squares":   func(c *Checkpoint) { c.SumSq[0] = -1 },
		"beyond the config":  func(c *Checkpoint) { c.Iterations = cfg.Iterations + 1 },
		"other observations": func(c *Checkpoint) { c.Sum, c.SumSq = c.Sum[:2], c.SumSq[:2] },
		"corrupt policy":     func(c *Checkpoint) { c.Actor = []byte("{") },
		"corrupt source":     func(c *Checkpoint) { c.Rng = []byte{1} },
	} {
		c := clone()
		change(c)
		if _, err := Resume(context.Background(), pendulums(t, 1), cfg, c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	other := cfg
	other.Hidden = []int{5}
	if _, err := Resume(context.Background(), pendulums(t, 1), other, clone()); err == nil || !strings.Contains(err.Error(), "shape") {
		t.Errorf("a policy of another shape: %v", err)
	}

	var buf bytes.Buffer
	if err := good.Write(&buf); err != nil {
		t.Fatal(err)
	}
	text := buf.String()
	for name, in := range map[string]string{
		"not JSON":      "{",
		"version":       strings.Replace(text, `"version":1`, `"version":9`, 1),
		"unknown field": strings.Replace(text, `{"version"`, `{"extra":1,"version"`, 1),
		"bad counters":  strings.Replace(text, `"iterations":3`, `"iterations":0`, 1),
	} {
		if _, err := ReadCheckpoint(strings.NewReader(in)); err == nil {
			t.Errorf("%s: read", name)
		}
	}
}

// TestStoredCheckpointFormatV1 reads the stored checkpoint of format version 1
// (see internal/formattest), compares the policy's actions on fixed
// observations with the stored ones, and resumes it to the end of the run.
func TestStoredCheckpointFormatV1(t *testing.T) {
	cfg := checkpointConfig([]int{4})
	const name = "checkpoint-v1"
	if *formattest.Update {
		var buf bytes.Buffer
		run := cfg
		run.CheckpointEvery = 3
		run.OnCheckpoint = func(c *Checkpoint) error {
			if buf.Len() == 0 {
				return c.Write(&buf)
			}
			return nil
		}
		if _, err := Train(context.Background(), pendulums(t, 1), run); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, name+".json", buf.Bytes())
	}
	read := func() *Checkpoint {
		cp, err := ReadCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
		if err != nil {
			t.Fatalf("a stored checkpoint of version 1 no longer reads: %v", err)
		}
		return cp
	}
	cp := read()
	if cp.Iterations != 3 {
		t.Fatalf("checkpoint after %d updates", cp.Iterations)
	}
	at := cfg
	at.Iterations = cp.Iterations
	res, err := Resume(context.Background(), pendulums(t, 1), at, cp)
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, name+".actions.json", formattest.Outputs(3, res.Policy()), 1e-9)
	end, err := Resume(context.Background(), pendulums(t, 1), cfg, read())
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	if end.Steps <= res.Steps {
		t.Fatalf("resumed to step %d from %d", end.Steps, res.Steps)
	}
}
