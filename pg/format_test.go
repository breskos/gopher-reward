package pg

import (
	"bytes"
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/formattest"
)

// The stored checkpoints of format version 1 (see internal/formattest): a
// categorical PPO run, a Gaussian PPO run with a constraint and a multi-discrete
// run (the dials have no environment snapshot). Each test reads the file, resumes it without further steps, compares the
// actor's outputs on fixed observations with the stored ones, and resumes it to
// the end of the run.
func checkStoredPG(t *testing.T, name string, mk func() (env.Env, error), dim int, envState bool, cfg Config) {
	t.Helper()
	ctx := context.Background()
	newEnv := func() env.Env {
		e, err := mk()
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	if *formattest.Update {
		var buf bytes.Buffer
		run := cfg
		run.CheckpointEvery = cfg.TotalSteps / cfg.Rollout / 2
		run.OnCheckpoint = func(c *Checkpoint) error {
			if buf.Len() == 0 {
				return c.Write(&buf)
			}
			return nil
		}
		if _, err := Train(ctx, newEnv(), run); err != nil {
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
	if cp.Steps() != cfg.TotalSteps/2 || cp.HasEnvState() != envState {
		t.Fatalf("checkpoint at step %d, environment state %v", cp.Steps(), cp.HasEnvState())
	}
	at := cfg
	at.TotalSteps = cp.Steps()
	res, err := Resume(ctx, newEnv(), at, cp)
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, name+".actor.json", formattest.Outputs(dim, func(obs []float64) []float64 {
		v, err := res.Actor.Predict(obs)
		if err != nil {
			t.Fatal(err)
		}
		return v
	}), 1e-9)
	end, err := Resume(ctx, newEnv(), cfg, read())
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	if end.Steps != cfg.TotalSteps {
		t.Fatalf("resumed to step %d, want %d", end.Steps, cfg.TotalSteps)
	}
}

func TestStoredCheckpointFormatV1(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewCartPole(nil) }
	checkStoredPG(t, "checkpoint-v1", mk, 4, true, smallConfig(PPO, 3))
}

func TestStoredCheckpointFormatV1Constrained(t *testing.T) {
	mk := func() (env.Env, error) {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			return nil, err
		}
		return env.WithActionCost(p, func(a, _ []float64) float64 { return a[0] * a[0] })
	}
	cfg := smallConfig(PPO, 4)
	cfg.Constraint = &Constraint{Limit: 1, LearningRate: 0.05, KP: 0.1, KD: 0.1, Smoothing: 0.5}
	checkStoredPG(t, "checkpoint-v1-constrained", mk, 3, true, cfg)
}

func TestStoredCheckpointFormatV1MultiDiscrete(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewDials() }
	checkStoredPG(t, "checkpoint-v1-multi-discrete", mk, 6, false, smallConfig(TRPO, 5))
}

// A checkpoint with the state-dependent noise of GSDE (v0.37) stores the log
// deviations and their Adam moments in the field "sde".
func TestStoredCheckpointFormatV1GSDE(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	checkStoredPG(t, "checkpoint-v1-gsde", mk, 3, true, gsdeConfig(6))
}

func TestStoredCheckpointFormatV1Constraints(t *testing.T) {
	mk := func() (env.Env, error) {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			return nil, err
		}
		return env.WithCosts(p, 2, func(a, obs []float64) []float64 { return []float64{a[0] * a[0], obs[2] * obs[2]} })
	}
	cfg := smallConfig(A2C, 5)
	cfg.Constraints = []Constraint{{Limit: 1, LearningRate: 0.05}, {Limit: 5, LearningRate: 0.05, KP: 0.1, Smoothing: 0.5}}
	checkStoredPG(t, "checkpoint-v1-constraints", mk, 3, true, cfg)
}
