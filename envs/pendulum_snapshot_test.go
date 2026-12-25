package envs

import (
	"math/rand/v2"
	"testing"
)

func TestPendulumSnapshotContinuesExactly(t *testing.T) {
	a, err := NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Reset(rand.New(rand.NewPCG(1, 2))); err != nil {
		t.Fatal(err)
	}
	for range 7 {
		if _, err := a.Step([]float64{0.5}); err != nil {
			t.Fatal(err)
		}
	}
	data, err := a.Snapshot()
	if err != nil {
		t.Fatal(err)
	}
	b, _ := NewPendulum(nil)
	if err := b.Restore(data); err != nil {
		t.Fatal(err)
	}
	for i := range 30 {
		act := []float64{float64(i%5) - 2}
		sa, err := a.Step(act)
		if err != nil {
			t.Fatal(err)
		}
		sb, err := b.Step(act)
		if err != nil {
			t.Fatal(err)
		}
		if sa.Reward != sb.Reward || sa.Terminated != sb.Terminated || sa.Truncated != sb.Truncated {
			t.Fatalf("step %d: reward or flags differ", i)
		}
		for j := range sa.Observation {
			if sa.Observation[j] != sb.Observation[j] {
				t.Fatalf("step %d: observation %d differs", i, j)
			}
		}
	}
}

func TestPendulumRestoreRejectsBadState(t *testing.T) {
	p, _ := NewPendulum(nil)
	if err := p.Restore([]byte("{")); err == nil {
		t.Error("malformed state restored")
	}
	if err := p.Restore([]byte(`{"steps":-1}`)); err == nil {
		t.Error("negative steps restored")
	}
}
