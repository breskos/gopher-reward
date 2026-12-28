package sac

import (
	"bytes"
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/formattest"
)

// The stored checkpoints of format version 1 (see internal/formattest): a plain
// run, one with a quantile ensemble, one with REDQ and one with a constraint. Each test reads the
// file, resumes it without further steps, compares the deterministic actions on
// fixed observations with the stored ones, and resumes it to the end of the run.
func checkStoredSAC(t *testing.T, name string, mk func() (env.Env, error), cfg Config) {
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
		run.CheckpointEvery = cfg.TotalSteps / 2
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
	if cp.Steps != cfg.TotalSteps/2 || !cp.HasEnvState() {
		t.Fatalf("checkpoint at step %d, environment state %v", cp.Steps, cp.HasEnvState())
	}
	at := cfg
	at.TotalSteps = cp.Steps
	res, err := Resume(ctx, newEnv(), at, cp)
	if err != nil {
		t.Fatal(err)
	}
	act := res.Policy()
	formattest.Values(t, name+".actions.json", append(formattest.Outputs(3, act), math.Log(res.Alpha)), 1e-9)
	end, err := Resume(ctx, newEnv(), cfg, read())
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	if end.Steps != cfg.TotalSteps || end.Updates <= res.Updates {
		t.Fatalf("resumed to step %d with %d updates", end.Steps, end.Updates)
	}
}

func TestStoredCheckpointFormatV1(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	checkStoredSAC(t, "checkpoint-v1", mk, smallSAC(3))
}

func TestStoredCheckpointFormatV1WithEnsemble(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	cfg := smallSAC(4)
	cfg.Critics, cfg.Quantiles, cfg.Drop = 3, 5, 1
	checkStoredSAC(t, "checkpoint-v1-ensemble", mk, cfg)
}

func TestStoredCheckpointFormatV1WithREDQ(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	cfg := smallSAC(6)
	cfg.REDQ, cfg.Critics, cfg.Subset = true, 4, 2
	checkStoredSAC(t, "checkpoint-v1-redq", mk, cfg)
}

func TestStoredCheckpointFormatV1WithConstraint(t *testing.T) {
	mk := func() (env.Env, error) {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			return nil, err
		}
		return env.WithActionCost(p, func(a, _ []float64) float64 { return math.Abs(a[0]) })
	}
	cfg := smallSAC(5)
	cfg.Constraint = &Constraint{Limit: 10, LearningRate: 0.05, KP: 0.1, Smoothing: 0.5}
	checkStoredSAC(t, "checkpoint-v1-constraint", mk, cfg)
}

func TestStoredCheckpointFormatV1WithConstraints(t *testing.T) {
	mk := func() (env.Env, error) {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			return nil, err
		}
		return env.WithCosts(p, 2, func(a, obs []float64) []float64 { return []float64{math.Abs(a[0]), math.Abs(obs[2])} })
	}
	cfg := smallSAC(8)
	cfg.Constraints = []Constraint{{Limit: 10, LearningRate: 0.05}, {Limit: 20, LearningRate: 0.05, KP: 0.1, Smoothing: 0.5}}
	checkStoredSAC(t, "checkpoint-v1-constraints", mk, cfg)
}

func TestStoredCheckpointFormatV1WithCrossQBatchNorm(t *testing.T) {
	mk := func() (env.Env, error) { return envs.NewPendulum(nil) }
	cfg := smallSAC(9)
	cfg.CrossQ, cfg.Beta1 = true, 0.5
	cfg.BatchNorm = &nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 20}
	checkStoredSAC(t, "checkpoint-v1-crossq-batchnorm", mk, cfg)
}
