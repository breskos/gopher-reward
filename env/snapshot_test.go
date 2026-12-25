package env

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

// snapCounter is an environment whose state is one number. It can fail its
// snapshot and restore on request.
type snapCounter struct {
	seqEnv
	n       int
	snapErr error
}

func (c *snapCounter) Snapshot() ([]byte, error) {
	if c.snapErr != nil {
		return nil, c.snapErr
	}
	return json.Marshal(c.n)
}

func (c *snapCounter) Restore(data []byte) error {
	var n int
	if err := json.Unmarshal(data, &n); err != nil {
		return err
	}
	c.n = n
	return nil
}

func newSnapCounter(t *testing.T, n int) *snapCounter {
	t.Helper()
	return &snapCounter{seqEnv: seqEnv{obs: [][]float64{{0}}, obsSpace: boxOf(t, 1)}, n: n}
}

func TestSnapshotOfUnsupportedEnvironment(t *testing.T) {
	plain := &seqEnv{obs: [][]float64{{0}}}
	if _, err := SnapshotOf(plain); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("SnapshotOf: got %v, want ErrUnsupported", err)
	}
	if err := RestoreOf(plain, []byte("1")); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("RestoreOf: got %v, want ErrUnsupported", err)
	}
}

func TestSnapshotOfSupportedEnvironment(t *testing.T) {
	a := newSnapCounter(t, 42)
	data, err := SnapshotOf(a)
	if err != nil {
		t.Fatal(err)
	}
	b := newSnapCounter(t, 0)
	if err := RestoreOf(b, data); err != nil {
		t.Fatal(err)
	}
	if b.n != 42 {
		t.Fatalf("restored %d, want 42", b.n)
	}
	a.snapErr = errors.New("disk")
	if _, err := SnapshotOf(a); err == nil || !strings.Contains(err.Error(), "disk") {
		t.Fatalf("a failing snapshot: got %v", err)
	}
}

func TestTimeLimitSnapshotRoundTrip(t *testing.T) {
	inner := newSnapCounter(t, 3)
	tl, err := TimeLimit(inner, 10)
	if err != nil {
		t.Fatal(err)
	}
	for range 4 {
		if _, err := tl.Step(nil); err != nil {
			t.Fatal(err)
		}
	}
	data, err := SnapshotOf(tl)
	if err != nil {
		t.Fatal(err)
	}

	inner2 := newSnapCounter(t, 0)
	tl2, err := TimeLimit(inner2, 10)
	if err != nil {
		t.Fatal(err)
	}
	if err := RestoreOf(tl2, data); err != nil {
		t.Fatal(err)
	}
	if tl2.(*timeLimit).steps != 4 || inner2.n != 3 {
		t.Fatalf("restored %d steps and inner %d, want 4 and 3", tl2.(*timeLimit).steps, inner2.n)
	}
}

func TestTimeLimitSnapshotNeedsAnInnerSnapshot(t *testing.T) {
	tl, err := TimeLimit(&seqEnv{obs: [][]float64{{0}}}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := SnapshotOf(tl); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("got %v, want ErrUnsupported", err)
	}
}

func TestTimeLimitRestoreRejectsBadState(t *testing.T) {
	inner := newSnapCounter(t, 1)
	tl, err := TimeLimit(inner, 5)
	if err != nil {
		t.Fatal(err)
	}
	valid, err := json.Marshal(timeLimitState{Steps: 2, Inner: []byte("7")})
	if err != nil {
		t.Fatal(err)
	}
	cases := map[string][]byte{
		"not json":       []byte("[1,"),
		"negative steps": mustJSON(t, timeLimitState{Steps: -1, Inner: []byte("7")}),
		"too many steps": mustJSON(t, timeLimitState{Steps: 6, Inner: []byte("7")}),
		"bad inner":      mustJSON(t, timeLimitState{Steps: 2, Inner: []byte("not a number")}),
	}
	for name, data := range cases {
		if err := tl.(*timeLimit).Restore(data); err == nil {
			t.Errorf("%s: restored without error", name)
		}
	}
	if tl.(*timeLimit).steps != 0 || inner.n != 1 {
		t.Fatalf("a failed restore changed the state: steps %d, inner %d", tl.(*timeLimit).steps, inner.n)
	}
	if err := tl.(*timeLimit).Restore(valid); err != nil {
		t.Fatal(err)
	}
	if tl.(*timeLimit).steps != 2 || inner.n != 7 {
		t.Fatalf("restored %d steps and inner %d, want 2 and 7", tl.(*timeLimit).steps, inner.n)
	}

	plainTL, err := TimeLimit(&seqEnv{obs: [][]float64{{0}}}, 5)
	if err != nil {
		t.Fatal(err)
	}
	if err := plainTL.(*timeLimit).Restore(valid); !errors.Is(err, errors.ErrUnsupported) {
		t.Fatalf("a time limit over an environment without snapshot: got %v", err)
	}
}

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return b
}
