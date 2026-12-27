package td3

import (
	"bytes"
	"context"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredCheckpointFormatV1 reads the stored checkpoint of format version 1
// (see internal/formattest), resumes it without further steps, compares the
// deterministic actions on fixed observations with the stored ones, and
// resumes it to the end of the run.
func TestStoredCheckpointFormatV1(t *testing.T) {
	ctx := context.Background()
	cfg := smallTD3(3)
	const name = "checkpoint-v1"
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
		if _, err := Train(ctx, tdPendulum(t), run); err != nil {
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
	res, err := Resume(ctx, tdPendulum(t), at, cp)
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, name+".actions.json", formattest.Outputs(3, Deterministic(res)), 1e-9)
	end, err := Resume(ctx, tdPendulum(t), cfg, read())
	if err != nil {
		t.Fatalf("the stored checkpoint does not resume: %v", err)
	}
	if end.Steps != cfg.TotalSteps || end.Updates <= res.Updates {
		t.Fatalf("resumed to step %d with %d updates", end.Steps, end.Updates)
	}
}
