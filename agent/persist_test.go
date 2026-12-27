package agent

import (
	"bytes"
	"context"
	"strings"
	"testing"
)

// A loaded agent serves the same decisions as the saved one, keeps the
// decisions that were waiting for a reward, and still holds its versions.
func TestSaveLoadContinuesAfterRestart(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(true), Seed: 3}
	a := newAgent(t, cfg)
	feed(t, a, 400)
	if s, err := a.Retrain(context.Background()); err != nil || !s.Swapped {
		t.Fatalf("setup swap: %+v %v", s, err)
	}
	waiting, err := a.Act([]float64{1})
	if err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	b, err := Read(&buf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if b.Version() != a.Version() || b.Drifted() != a.Drifted() {
		t.Fatalf("version %d drifted %v after load, want %d %v", b.Version(), b.Drifted(), a.Version(), a.Drifted())
	}
	if err := b.Reward(waiting.ID, 1); err != nil {
		t.Fatalf("decision waiting before the save: %v", err)
	}
	if err := a.Reward(waiting.ID, 1); err != nil {
		t.Fatal(err)
	}
	for range 30 {
		da, err := a.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		db, err := b.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		if da != db {
			t.Fatalf("decision after load %+v, want %+v", db, da)
		}
		if err := a.Reward(da.ID, 1); err != nil {
			t.Fatal(err)
		}
		if err := b.Reward(db.ID, 1); err != nil {
			t.Fatal(err)
		}
	}
	if err := b.Rollback(1); err != nil {
		t.Fatalf("version kept across the restart: %v", err)
	}
}

func TestSaveLoadKeepsDrift(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, MinEvents: 50, LogSize: 2000, New: swapping(false)}
	a := newAgent(t, cfg)
	for i := range 600 {
		d, err := a.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		r := 0.2
		if i >= 300 {
			r = 0.8
		}
		if err := a.Reward(d.ID, r); err != nil {
			t.Fatal(err)
		}
	}
	if !a.Drifted() {
		t.Fatal("setup: no drift detected")
	}
	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	b, err := Read(&buf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !b.Drifted() {
		t.Fatal("drift flag lost across the restart")
	}
}

func TestLoadRejectsMismatchedState(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, New: swapping(false)}
	a := newAgent(t, cfg)
	feed(t, a, 20)
	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	saved := buf.String()

	if _, err := Read(strings.NewReader(saved), Config{Actions: 3, Dim: 1, New: swapping(false)}); err == nil {
		t.Error("loaded with a different number of actions")
	}
	if _, err := Read(strings.NewReader(saved), Config{Actions: 2, Dim: 4, New: swapping(false)}); err == nil {
		t.Error("loaded with a different feature count")
	}
	if _, err := Read(strings.NewReader(strings.Replace(saved, `"format":1`, `"format":9`, 1)), cfg); err == nil {
		t.Error("loaded an unknown format")
	}
	if _, err := Read(strings.NewReader("{"), cfg); err == nil {
		t.Error("loaded broken JSON")
	}
}

// The counts of Stats survive a write and a read, so a reloaded service's
// counters go on from where they were.
func TestSaveLoadKeepsTheStats(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(true), Seed: 3}
	a := newAgent(t, cfg)
	feed(t, a, 300)
	if _, err := a.Retrain(context.Background()); err != nil {
		t.Fatal(err)
	}
	if err := a.Rollback(1); err != nil {
		t.Fatal(err)
	}
	want := a.Stats()
	if want.Decisions != 300 || want.Accepted != 1 || want.Rollbacks != 1 {
		t.Fatalf("setup counts %+v", want)
	}
	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	b, err := Read(&buf, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if got := b.Stats(); got != want {
		t.Fatalf("counts %+v after a load, want %+v", got, want)
	}
	feed(t, b, 5)
	if got := b.Stats(); got.Decisions != 305 || got.Rewards != want.Rewards+5 {
		t.Fatalf("counts %+v after five more decisions", got)
	}
}
