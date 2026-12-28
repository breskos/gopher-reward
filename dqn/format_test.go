package dqn

import (
	"bytes"
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/formattest"
)

// The stored checkpoints of format version 1 (see internal/formattest). Each
// test reads the file, resumes it without further steps and compares the
// Q-values on fixed observations with the stored ones, then resumes it to the
// end of its run, which needs the replay, the optimizer and the random sources.

// qOutputs returns the Q-values of q on the probes of size dim.
func qOutputs(t *testing.T, q Values, dim int) []float64 {
	t.Helper()
	return formattest.Outputs(dim, func(obs []float64) []float64 {
		v, err := q.Predict(obs)
		if err != nil {
			t.Fatal(err)
		}
		return v
	})
}

func checkStoredDQN(t *testing.T, name string, cfg Config) {
	t.Helper()
	ctx := context.Background()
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
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Train(ctx, e, run); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, name+".json", buf.Bytes())
	}
	cp, err := ReadCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
	if err != nil {
		t.Fatalf("a stored checkpoint of version 1 no longer reads: %v", err)
	}
	if cp.Steps != cfg.TotalSteps/2 || !cp.HasEnvState() {
		t.Fatalf("checkpoint at step %d, environment state %v", cp.Steps, cp.HasEnvState())
	}
	at := cfg
	at.TotalSteps = cp.Steps
	e, _ := envs.NewCartPole(nil)
	res, err := Resume(ctx, e, at, cp)
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, name+".q.json", qOutputs(t, res.values(), 4), 1e-9)

	cp, _ = ReadCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
	e, _ = envs.NewCartPole(nil)
	end, err := Resume(ctx, e, cfg, cp)
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	if end.Steps != cfg.TotalSteps || end.Updates <= res.Updates {
		t.Fatalf("resumed to step %d with %d updates, want %d steps and more than %d updates", end.Steps, end.Updates, cfg.TotalSteps, res.Updates)
	}
}

func TestStoredCheckpointFormatV1(t *testing.T) {
	checkStoredDQN(t, "checkpoint-v1", smallDQN(3))
}

// The checkpoint of a run with every option that has state of its own: the
// priority tree, the n-step window, the noisy layers and their random source,
// the quantiles, and the best network of KeepBest.
func TestStoredCheckpointFormatV1WithEveryOption(t *testing.T) {
	cfg := smallDQN(4)
	cfg.Prioritized, cfg.NSteps, cfg.Noisy, cfg.Dueling, cfg.Quantiles, cfg.Double = true, 3, true, true, 5, true
	cfg.KeepBest, cfg.CheckEvery, cfg.CheckEpisodes = true, 100, 2
	cfg.CheckEnv = cartPole
	checkStoredDQN(t, "checkpoint-v1-every-option", cfg)
}

// The checkpoint of a categorical run (Atoms) with dueling and noisy layers.
func TestStoredCheckpointFormatV1Categorical(t *testing.T) {
	cfg := smallDQN(8)
	cfg.Atoms, cfg.VMin, cfg.VMax, cfg.Dueling, cfg.Noisy, cfg.Prioritized = 11, 0, 50, true, true, true
	checkStoredDQN(t, "checkpoint-v1-categorical", cfg)
}

// The stored value function of a categorical run, as Categorical.Write writes it.
func TestStoredCategoricalFormatV1(t *testing.T) {
	if *formattest.Update {
		cfg := smallDQN(9)
		cfg.Atoms, cfg.VMin, cfg.VMax = 7, 0, 30
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := res.Categorical.Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, "categorical-v1.json", buf.Bytes())
	}
	c, err := ReadCategorical(bytes.NewReader(formattest.Read(t, "categorical-v1.json")))
	if err != nil {
		t.Fatalf("a stored categorical value function of version 1 no longer reads: %v", err)
	}
	formattest.Values(t, "categorical-v1.values.json", qOutputs(t, c, 4), 1e-9)
}

func TestStoredBranchCheckpointFormatV1(t *testing.T) {
	ctx := context.Background()
	cfg := smallBranch(5)
	cfg.TotalSteps = 1000
	if *formattest.Update {
		var buf bytes.Buffer
		run := cfg
		run.CheckpointEvery = 500
		run.OnBranchCheckpoint = func(c *BranchCheckpoint) error {
			if buf.Len() == 0 {
				return c.Write(&buf)
			}
			return nil
		}
		if _, err := TrainBranching(ctx, dials(t), run); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, "branch-checkpoint-v1.json", buf.Bytes())
	}
	read := func() *BranchCheckpoint {
		cp, err := ReadBranchCheckpoint(bytes.NewReader(formattest.Read(t, "branch-checkpoint-v1.json")))
		if err != nil {
			t.Fatalf("a stored branching checkpoint of version 1 no longer reads: %v", err)
		}
		return cp
	}
	cp := read()
	at := cfg
	at.TotalSteps = cp.Steps
	res, err := ResumeBranching(ctx, dials(t), at, cp)
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, "branch-checkpoint-v1.q.json", qOutputs(t, res.Q, 6), 1e-9)
	end, err := ResumeBranching(ctx, dials(t), cfg, read())
	if err != nil {
		t.Fatalf("the stored branching checkpoint does not resume: %v", err)
	}
	if end.Steps != cfg.TotalSteps {
		t.Fatalf("resumed to step %d, want %d", end.Steps, cfg.TotalSteps)
	}
}
