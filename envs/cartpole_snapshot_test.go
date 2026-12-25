package envs

import (
	"math/rand/v2"
	"testing"
)

func TestCartPoleSnapshotContinuesExactly(t *testing.T) {
	a, err := NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Reset(rand.New(rand.NewPCG(1, 2))); err != nil {
		t.Fatal(err)
	}
	for i := range 10 {
		if _, err := a.Step([]float64{float64(i % 2)}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := a.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	b, err := NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := b.Restore(data); err != nil {
		t.Fatal(err)
	}
	for i := range 50 {
		act := []float64{float64((i / 3) % 2)}
		sa, err := a.Step(act)
		if err != nil {
			t.Fatal(err)
		}
		sb, err := b.Step(act)
		if err != nil {
			t.Fatal(err)
		}
		if sa.Reward != sb.Reward || sa.Terminated != sb.Terminated || sa.Truncated != sb.Truncated {
			t.Fatalf("step %d: flags or reward differ", i)
		}
		for j := range sa.Observation {
			if sa.Observation[j] != sb.Observation[j] {
				t.Fatalf("step %d: observation %d differs", i, j)
			}
		}
		if sa.Done() {
			break
		}
	}
}

func TestCartPoleRestoreRejectsBadState(t *testing.T) {
	c, err := NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := c.Reset(rand.New(rand.NewPCG(3, 4))); err != nil {
		t.Fatal(err)
	}
	before, err := c.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if err := c.Restore([]byte("{")); err == nil {
		t.Error("malformed state restored")
	}
	if err := c.Restore([]byte(`{"state":[0,0,0,0],"steps":-3,"ready":true}`)); err == nil {
		t.Error("negative steps restored")
	}
	after, err := c.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	if string(before) != string(after) {
		t.Fatalf("a failed restore changed the state: %s -> %s", before, after)
	}
}
