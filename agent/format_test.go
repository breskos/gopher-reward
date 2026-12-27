package agent

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredAgentFormatV1 reads the stored state of an agent (see
// internal/formattest) that has served decisions, learned from rewards, kept
// some decisions waiting and swapped a retrained policy in. It compares the
// counts, the version and the next decision with the stored values.
func TestStoredAgentFormatV1(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 2, Epsilon: 0.1, MinEvents: 50, Seed: 3}
	const file = "agent-v1.json"
	if *formattest.Update {
		a, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(5, 6))
		for i := 0; i < 300; i++ {
			x := []float64{rng.Float64(), 1}
			d, err := a.Act(x)
			if err != nil {
				t.Fatal(err)
			}
			if i%10 == 9 {
				continue // left waiting for its reward
			}
			r := 0.0
			if (d.Action == 1) == (x[0] > 0.5) {
				r = 1
			}
			if err := a.Reward(d.ID, r); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := a.Retrain(t.Context()); err != nil {
			t.Fatal(err)
		}
		var buf bytes.Buffer
		if err := a.Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, file, buf.Bytes())
	}
	a, err := Read(bytes.NewReader(formattest.Read(t, file)), cfg)
	if err != nil {
		t.Fatalf("a stored agent of version 1 no longer reads: %v", err)
	}
	s := a.Stats()
	// The stored file predates the saved counts: its agent counts from zero.
	if !bytes.Contains(formattest.Read(t, file), []byte(`"stats"`)) && (s.Decisions != 0 || s.Rewards != 0) {
		t.Fatalf("counts %+v from a state without them", s)
	}
	d, err := a.Act([]float64{0.8, 1})
	if err != nil {
		t.Fatal(err)
	}
	formattest.Values(t, "agent-v1.values.json", []float64{
		float64(s.Pending), float64(a.Version()), float64(d.Action), d.Probability,
	}, 1e-9)
}
