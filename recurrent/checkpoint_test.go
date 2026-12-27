package recurrent

import (
	"bytes"
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/formattest"
)

// recurrentCase is a configuration and its environment for the checkpoint
// tests: discrete actions on cart-pole and a Gaussian policy on the delayed
// target.
type recurrentCase struct {
	name string
	cfg  Config
	env  func(t *testing.T) env.Env
}

func recurrentCases() []recurrentCase {
	cart := func(t *testing.T) env.Env {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	target := func(t *testing.T) env.Env {
		e, err := envs.NewDelayedTarget(3)
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	box := Config{TotalSteps: 200, Cell: "lstm", Hidden: 8, EpisodesPerUpdate: 4, Epochs: 1, MiniBatch: 2, Seed: 5}
	return []recurrentCase{
		{"gru cart-pole", smallRecurrent("gru"), cart},
		{"lstm cart-pole", smallRecurrent("lstm"), cart},
		{"lstm gaussian", box, target},
	}
}

func checkpointsOf(t *testing.T, c recurrentCase, every int) (*Result, []*Checkpoint) {
	t.Helper()
	var cps []*Checkpoint
	cfg := c.cfg
	cfg.CheckpointEvery = every
	cfg.OnCheckpoint = func(cp *Checkpoint) error {
		var buf bytes.Buffer
		if err := cp.Write(&buf); err != nil {
			return err
		}
		back, err := ReadCheckpoint(&buf)
		if err != nil {
			return err
		}
		cps = append(cps, back)
		return nil
	}
	res, err := Train(context.Background(), c.env(t), cfg)
	if err != nil {
		t.Fatal(err)
	}
	return res, cps
}

func requireSameRecurrent(t *testing.T, name string, want, got *Result) {
	t.Helper()
	if got.Steps != want.Steps || got.updates != want.updates || len(got.Returns) != len(want.Returns) {
		t.Fatalf("%s: %d steps, %d updates, %d episodes; want %d, %d, %d", name,
			got.Steps, got.updates, len(got.Returns), want.Steps, want.updates, len(want.Returns))
	}
	for i := range want.Returns {
		if got.Returns[i] != want.Returns[i] {
			t.Fatalf("%s: return %d is %v, want %v", name, i, got.Returns[i], want.Returns[i])
		}
	}
	a, b := tensorsOf(want.Net.(cell)), tensorsOf(got.Net.(cell))
	for i := range a {
		for j := range a[i] {
			if math.Float64bits(a[i][j]) != math.Float64bits(b[i][j]) {
				t.Fatalf("%s: tensor %d value %d is %v, want %v", name, i, j, b[i][j], a[i][j])
			}
		}
	}
	for j := range want.LogStd {
		if got.LogStd[j] != want.LogStd[j] {
			t.Fatalf("%s: log deviation %d differs", name, j)
		}
	}
}

// A run resumed from any of its checkpoints, after a write and a read, gives the
// same steps, returns and networks as the uninterrupted run, bit for bit.
func TestRecurrentResumeMatchesUninterruptedRun(t *testing.T) {
	for _, c := range recurrentCases() {
		full, cps := checkpointsOf(t, c, 2)
		if len(cps) < 2 {
			t.Fatalf("%s: %d checkpoints", c.name, len(cps))
		}
		plain, err := Train(context.Background(), c.env(t), c.cfg)
		if err != nil {
			t.Fatal(err)
		}
		requireSameRecurrent(t, c.name+" without checkpoints", full, plain)
		for _, cp := range cps {
			got, err := Resume(context.Background(), c.env(t), c.cfg, cp)
			if err != nil {
				t.Fatalf("%s: resume after update %d: %v", c.name, cp.Updates, err)
			}
			requireSameRecurrent(t, c.name, full, got)
		}
	}
}

func TestRecurrentCheckpointErrors(t *testing.T) {
	cs := recurrentCases()
	ctx := context.Background()
	for name, change := range map[string]func(*Config){
		"negative": func(c *Config) { c.CheckpointEvery = -1 },
		"no sink":  func(c *Config) { c.CheckpointEvery = 1 },
	} {
		cfg := cs[0].cfg
		change(&cfg)
		if _, err := Train(ctx, cs[0].env(t), cfg); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: error %v, want ErrConfig", name, err)
		}
	}
	if _, err := Resume(ctx, cs[0].env(t), cs[0].cfg, nil); err == nil {
		t.Error("a resume without a checkpoint was accepted")
	}
	stop := errors.New("stop")
	cfg := cs[0].cfg
	cfg.CheckpointEvery, cfg.OnCheckpoint = 1, func(*Checkpoint) error { return stop }
	if _, err := Train(ctx, cs[0].env(t), cfg); !errors.Is(err, stop) {
		t.Errorf("the error of OnCheckpoint was not returned: %v", err)
	}

	_, disc := checkpointsOf(t, cs[0], 2)
	_, gauss := checkpointsOf(t, cs[2], 2)
	for name, tc := range map[string]struct {
		c      recurrentCase
		cp     *Checkpoint
		change func(*Checkpoint)
	}{
		"another cell":     {cs[0], disc[0], func(c *Checkpoint) { c.Cell = "lstm" }},
		"another space":    {cs[0], disc[0], func(c *Checkpoint) { c.Gaussian = true }},
		"policy tensors":   {cs[0], disc[0], func(c *Checkpoint) { c.Policy = c.Policy[1:] }},
		"value tensors":    {cs[0], disc[0], func(c *Checkpoint) { c.Value = c.Value[1:] }},
		"policy optimizer": {cs[0], disc[0], func(c *Checkpoint) { c.PolicyOpt.M = nil }},
		"value optimizer":  {cs[0], disc[0], func(c *Checkpoint) { c.ValueOpt.V = c.ValueOpt.V[:1] }},
		"optimizer size": {cs[0], disc[0], func(c *Checkpoint) {
			c.PolicyOpt.M = append([][]float64{{1}}, c.PolicyOpt.M[1:]...)
		}},
		"negative count": {cs[0], disc[0], func(c *Checkpoint) { c.PolicyOpt.T = -1 }},
		"random source":  {cs[0], disc[0], func(c *Checkpoint) { c.Rng = []byte{1} }},
		"no deviations":  {cs[2], gauss[0], func(c *Checkpoint) { c.StdOpt = nil }},
		"deviation size": {cs[2], gauss[0], func(c *Checkpoint) { c.LogStd = append(c.LogStd, 0) }},
	} {
		cp := *tc.cp
		cp.PolicyOpt.M = append([][]float64(nil), tc.cp.PolicyOpt.M...)
		tc.change(&cp)
		if _, err := Resume(ctx, tc.c.env(t), tc.c.cfg, &cp); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}

	var buf bytes.Buffer
	if err := disc[0].Write(&buf); err != nil {
		t.Fatal(err)
	}
	text := buf.String()
	for name, in := range map[string]string{
		"not JSON":      "{",
		"version":       strings.Replace(text, `"version":1`, `"version":9`, 1),
		"unknown field": strings.Replace(text, `{"version"`, `{"extra":1,"version"`, 1),
		"no update":     strings.Replace(text, `"updates":2`, `"updates":0`, 1),
	} {
		if _, err := ReadCheckpoint(strings.NewReader(in)); err == nil {
			t.Errorf("%s: read", name)
		}
	}
}

// TestStoredCheckpointFormatV1 reads the stored checkpoints of format version 1
// (see internal/formattest), resumes each to the end of its run and compares
// the policy's first outputs on fixed inputs with the stored ones.
func TestStoredCheckpointFormatV1(t *testing.T) {
	for i, c := range recurrentCases() {
		name := []string{"checkpoint-v1-gru", "checkpoint-v1-lstm", "checkpoint-v1-gaussian"}[i]
		if *formattest.Update {
			_, cps := checkpointsOf(t, c, 2)
			var buf bytes.Buffer
			if err := cps[0].Write(&buf); err != nil {
				t.Fatal(err)
			}
			formattest.Write(t, name+".json", buf.Bytes())
		}
		cp, err := ReadCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
		if err != nil {
			t.Fatalf("%s: a stored checkpoint of version 1 no longer reads: %v", c.name, err)
		}
		res, err := Resume(context.Background(), c.env(t), c.cfg, cp)
		if err != nil {
			t.Fatalf("%s: the stored checkpoint does not resume: %v", c.name, err)
		}
		obsDim := c.env(t).ObservationSpace().Dim()
		out := formattest.Outputs(obsDim, func(obs []float64) []float64 {
			y, _, err := res.Net.(cell).step(res.Net.(cell).newState(), obs)
			if err != nil {
				t.Fatal(err)
			}
			return y
		})
		formattest.Values(t, name+".outputs.json", out, 1e-9)
	}
}
