package dqn

import (
	"bytes"
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

// corruptCase changes one field of a valid checkpoint. The variant names the run
// the checkpoint comes from: "plain" (replay log), "prioritized" or "noisy".
type corruptCase struct {
	variant string
	mutate  func(c *Checkpoint)
	read    bool // refused when the file is read, not when the run resumes
	cfg     func(c *Config)
}

func dqnVariant(name string) func(*Config) {
	switch name {
	case "prioritized":
		return func(c *Config) { c.Prioritized, c.PriorityAlpha = true, 0.6 }
	case "noisy":
		return func(c *Config) { c.Noisy, c.NoisySigma, c.Dueling, c.Quantiles = true, 0.5, true, 4 }
	}
	return func(*Config) {}
}

// TestDQNCorruptCheckpointsAreRejected changes one field of a checkpoint at a
// time, for each kind of replay and network. Each change must be refused, when
// the file is read or when the run resumes.
func TestDQNCorruptCheckpointsAreRejected(t *testing.T) {
	cases := map[string]corruptCase{
		"no observation":           {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.Obs = nil }},
		"negative steps":           {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.Steps = -1 }},
		"negative updates":         {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.Updates = -1 }},
		"no optimizer":             {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.Optimizer = nil }},
		"no environment rng":       {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.EnvRng = nil }},
		"no network rng":           {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.NetRng = nil }},
		"no exploration rng":       {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.ExploreRng = nil }},
		"no batch rng":             {variant: "plain", read: true, mutate: func(c *Checkpoint) { c.BatchRng = nil }},
		"optimizer":                {variant: "plain", mutate: func(c *Checkpoint) { c.Optimizer = []byte("x") }},
		"environment rng":          {variant: "plain", mutate: func(c *Checkpoint) { c.EnvRng = []byte("x") }},
		"network rng":              {variant: "plain", mutate: func(c *Checkpoint) { c.NetRng = []byte("x") }},
		"exploration rng":          {variant: "plain", mutate: func(c *Checkpoint) { c.ExploreRng = []byte("x") }},
		"batch rng":                {variant: "plain", mutate: func(c *Checkpoint) { c.BatchRng = []byte("x") }},
		"environment state":        {variant: "plain", mutate: func(c *Checkpoint) { c.Env = []byte("{") }},
		"q network":                {variant: "plain", mutate: func(c *Checkpoint) { c.Q.Q = []byte("x") }},
		"target network":           {variant: "plain", mutate: func(c *Checkpoint) { c.Target.Q = []byte("x") }},
		"q kind":                   {variant: "plain", mutate: func(c *Checkpoint) { c.Q.Kind = "net" }},
		"no replay log":            {variant: "plain", mutate: func(c *Checkpoint) { c.Replay.Log = nil }},
		"replay capacity zero":     {variant: "plain", mutate: func(c *Checkpoint) { c.Replay.Log.Capacity = 0 }},
		"replay other size":        {variant: "plain", mutate: func(c *Checkpoint) { c.Replay.Log.Capacity = 299 }},
		"replay of the other kind": {variant: "plain", cfg: func(c *Config) { c.Prioritized, c.PriorityAlpha = true, 0.6 }},
		"window of the wrong size": {variant: "plain", mutate: func(c *Checkpoint) {
			c.Window = []pendingState{{State: []float64{1}, Action: 0, Reward: 1}}
		}},
		"prioritized slots":             {variant: "prioritized", mutate: func(c *Checkpoint) { c.Replay.Ring = c.Replay.Ring[:10] }},
		"prioritized priorities":        {variant: "prioritized", mutate: func(c *Checkpoint) { c.Replay.Priorities = c.Replay.Priorities[:10] }},
		"prioritized position":          {variant: "prioritized", mutate: func(c *Checkpoint) { c.Replay.Next = -1 }},
		"prioritized count":             {variant: "prioritized", mutate: func(c *Checkpoint) { c.Replay.Count = 1 << 20 }},
		"prioritized priority":          {variant: "prioritized", mutate: func(c *Checkpoint) { c.Replay.Priorities[3] = -1 }},
		"prioritized of the other kind": {variant: "prioritized", cfg: func(c *Config) { c.Prioritized = false }},
		"noise size":                    {variant: "noisy", mutate: func(c *Checkpoint) { c.Q.SigW = c.Q.SigW[:1] }},
		"noise optimizer":               {variant: "noisy", mutate: func(c *Checkpoint) { c.Q.SigOpt = []byte("x") }},
		"trunk network":                 {variant: "noisy", mutate: func(c *Checkpoint) { c.Q.Trunk = []byte("x") }},
		"head network":                  {variant: "noisy", mutate: func(c *Checkpoint) { c.Q.Head = []byte("x") }},
		"noisy of the other kind":       {variant: "noisy", cfg: func(c *Config) { c.Noisy = false }},
		"best of the other kind":        {variant: "plain", mutate: func(c *Checkpoint) { c.Best = &learnerState{Kind: "net"} }},
	}
	bases := map[string][]*Checkpoint{}
	for _, v := range []string{"plain", "prioritized", "noisy"} {
		cfg := smallDQN(12)
		dqnVariant(v)(&cfg)
		_, bases[v] = trainDQN(t, cfg)
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c := roundTripDQN(t, bases[tc.variant][1])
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
			cfg := smallDQN(12)
			dqnVariant(tc.variant)(&cfg)
			if tc.cfg != nil {
				tc.cfg(&cfg)
			}
			if _, err := Resume(context.Background(), mustCart(t), cfg, back); err == nil {
				t.Fatal("the run resumed from the changed checkpoint")
			}
		})
	}
}

// TestDQNResumeFromBestCheckpoint resumes a run that keeps its best network and
// checks that the best network and its score come back.
func TestDQNResumeFromBestCheckpoint(t *testing.T) {
	cfg := smallDQN(13)
	cfg.KeepBest, cfg.CheckEvery, cfg.CheckEpisodes = true, 200, 2
	cfg.CheckEnv = func() env.Env { return mustCart(t) }
	full, cps := trainDQN(t, cfg)
	var withBest *Checkpoint
	for _, cp := range cps {
		if cp.Best != nil {
			withBest = cp
		}
	}
	if withBest == nil {
		t.Fatal("no checkpoint holds a best network")
	}
	resume := cfg
	resume.CheckpointEvery, resume.OnCheckpoint = 0, nil
	got, err := Resume(context.Background(), mustCart(t), resume, roundTripDQN(t, withBest))
	if err != nil {
		t.Fatal(err)
	}
	if got.BestScore != full.BestScore || got.BestStep != full.BestStep {
		t.Fatalf("best %v at %d, want %v at %d", got.BestScore, got.BestStep, full.BestScore, full.BestStep)
	}
	requireSameDQN(t, full, got)
}
