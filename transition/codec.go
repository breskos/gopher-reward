package transition

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// FormatVersion is the version of the JSON format written by Encode. Decode
// refuses other versions.
const FormatVersion = 1

// file is the JSON form of a Log.
type file struct {
	Version     int          `json:"version"`
	Capacity    int          `json:"capacity"`
	StateDim    int          `json:"state_dim"`
	ActionDim   int          `json:"action_dim"`
	Transitions []Transition `json:"transitions"`
}

// Encode writes the log to w as JSON, oldest transition first.
func (l *Log) Encode(w io.Writer) error {
	l.mu.RLock()
	f := file{
		Version:   FormatVersion,
		Capacity:  l.capacity,
		StateDim:  l.stateDim,
		ActionDim: l.actionDim,
	}
	f.Transitions = make([]Transition, 0, len(l.buf))
	f.Transitions = append(f.Transitions, l.buf[l.next:]...)
	f.Transitions = append(f.Transitions, l.buf[:l.next]...)
	l.mu.RUnlock()

	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(f); err != nil {
		return fmt.Errorf("transition: encode log: %w", err)
	}
	return nil
}

// Decode reads a log written by Encode. It checks the version, the capacity,
// the lengths and every value of every transition, and returns an error for
// anything that is not a valid log.
func Decode(r io.Reader) (*Log, error) {
	var f file
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&f); err != nil {
		return nil, fmt.Errorf("transition: decode log: %w", err)
	}
	if dec.More() {
		return nil, errors.New("transition: decode log: unexpected data after the log")
	}
	if f.Version != FormatVersion {
		return nil, fmt.Errorf("transition: unsupported log version %d, want %d", f.Version, FormatVersion)
	}
	if f.Capacity < 1 {
		return nil, fmt.Errorf("transition: decode log: capacity %d must be at least 1", f.Capacity)
	}
	if len(f.Transitions) > f.Capacity {
		return nil, fmt.Errorf("transition: decode log: %d transitions exceed capacity %d",
			len(f.Transitions), f.Capacity)
	}
	if len(f.Transitions) > 0 && (f.StateDim < 1 || f.ActionDim < 1) {
		return nil, errors.New("transition: decode log: state and action dimensions must be set")
	}

	l, err := NewLog(f.Capacity)
	if err != nil {
		return nil, err
	}
	for i, t := range f.Transitions {
		if err := l.Append(t); err != nil {
			return nil, fmt.Errorf("transition: decode log: transition %d: %w", i, err)
		}
	}
	if len(f.Transitions) > 0 && (l.stateDim != f.StateDim || l.actionDim != f.ActionDim) {
		return nil, fmt.Errorf("transition: decode log: dimensions %d and %d do not match the transitions (%d and %d)",
			f.StateDim, f.ActionDim, l.stateDim, l.actionDim)
	}
	return l, nil
}

// Save writes the log to path. The file is replaced atomically: it is written
// to a temporary file first, so a crash never leaves a half-written log.
func Save(path string, l *Log) (err error) {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, filepath.Base(path)+".tmp*")
	if err != nil {
		return fmt.Errorf("transition: save log: %w", err)
	}
	defer func() {
		if err != nil {
			_ = tmp.Close()
			_ = os.Remove(tmp.Name())
		}
	}()
	// CreateTemp makes the file private; a saved log is ordinary data.
	if err = tmp.Chmod(0o644); err != nil {
		return fmt.Errorf("transition: save log: %w", err)
	}
	if err = l.Encode(tmp); err != nil {
		return err
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("transition: save log: %w", err)
	}
	if err = os.Rename(tmp.Name(), path); err != nil {
		return fmt.Errorf("transition: save log: %w", err)
	}
	return nil
}

// Load reads a log saved with Save.
func Load(path string) (*Log, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("transition: load log: %w", err)
	}
	defer func() { _ = f.Close() }() // read-only, so a close error changes nothing
	return Decode(f)
}
