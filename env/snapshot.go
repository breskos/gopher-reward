package env

import (
	"encoding/json"
	"errors"
	"fmt"
)

// Snapshotter is implemented by environments whose complete state can be saved
// and restored: after Restore, the environment continues exactly where Snapshot
// left it, for the same random source. A checkpoint of a training run needs it to
// continue an episode in progress; without it a resumed run starts a new episode.
//
// Snapshot returns the state as bytes that Restore reads. Restore checks what it
// reads and returns an error for anything it cannot use; it must not change the
// environment when it fails.
type Snapshotter interface {
	Snapshot() ([]byte, error)
	Restore(data []byte) error
}

// SnapshotOf returns the state of e. An environment that does not implement
// [Snapshotter] gives an error that wraps [errors.ErrUnsupported].
func SnapshotOf(e Env) ([]byte, error) {
	s, ok := e.(Snapshotter)
	if !ok {
		return nil, fmt.Errorf("env: %T has no snapshot, so its state cannot be saved: %w", e, errors.ErrUnsupported)
	}
	return s.Snapshot()
}

// RestoreOf restores the state of e from data written by [SnapshotOf]. An
// environment without a snapshot gives an error that wraps [errors.ErrUnsupported].
func RestoreOf(e Env, data []byte) error {
	s, ok := e.(Snapshotter)
	if !ok {
		return fmt.Errorf("env: %T has no snapshot, so its state cannot be restored: %w", e, errors.ErrUnsupported)
	}
	return s.Restore(data)
}

// timeLimitState is the saved state of a time limit: the steps taken and the
// state of the environment inside it.
type timeLimitState struct {
	Steps int    `json:"steps"`
	Inner []byte `json:"inner"`
}

// Snapshot saves the step count and the state of the wrapped environment. It
// fails with an error that wraps [errors.ErrUnsupported] when the inner
// environment has no snapshot.
func (t *timeLimit) Snapshot() ([]byte, error) {
	inner, err := SnapshotOf(t.inner)
	if err != nil {
		return nil, err
	}
	return json.Marshal(timeLimitState{Steps: t.steps, Inner: inner})
}

// Restore reads the state written by Snapshot.
func (t *timeLimit) Restore(data []byte) error {
	var s timeLimitState
	if err := json.Unmarshal(data, &s); err != nil {
		return fmt.Errorf("env: time limit state: %w", err)
	}
	if s.Steps < 0 || s.Steps > t.max {
		return fmt.Errorf("env: time limit state has %d steps, the limit is %d", s.Steps, t.max)
	}
	if err := RestoreOf(t.inner, s.Inner); err != nil {
		return err
	}
	t.steps = s.Steps
	return nil
}
