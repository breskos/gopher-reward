package transition

import (
	"errors"
	"fmt"
)

// LogState is the saved state of a Log: its capacity, the position of the
// oldest transition once it is full, the lengths of states and actions, and the
// transitions in storage order. Sampling draws storage slots, so the storage
// order is part of the state.
type LogState struct {
	Capacity  int          `json:"capacity"`
	Next      int          `json:"next"`
	StateDim  int          `json:"state_dim"`
	ActionDim int          `json:"action_dim"`
	Items     []Transition `json:"items"`
}

// State returns a copy of the state of the log.
func (l *Log) State() LogState {
	l.mu.RLock()
	defer l.mu.RUnlock()
	items := make([]Transition, len(l.buf))
	for i := range l.buf {
		items[i] = clone(l.buf[i])
	}
	return LogState{Capacity: l.capacity, Next: l.next, StateDim: l.stateDim, ActionDim: l.actionDim, Items: items}
}

// RestoreLog returns a log with the state s. It checks the state and returns an
// error for a state that a log could not have: more items than the capacity, a
// position outside the storage, a position other than zero before the log is
// full, or items of other lengths.
func RestoreLog(s LogState) (*Log, error) {
	if s.Capacity < 1 {
		return nil, fmt.Errorf("transition: log state capacity %d must be at least 1", s.Capacity)
	}
	if len(s.Items) > s.Capacity {
		return nil, fmt.Errorf("transition: log state has %d items for a capacity of %d", len(s.Items), s.Capacity)
	}
	if len(s.Items) < s.Capacity && s.Next != 0 {
		return nil, fmt.Errorf("transition: log state is not full (%d of %d) but its position is %d", len(s.Items), s.Capacity, s.Next)
	}
	if s.Next < 0 || (len(s.Items) > 0 && s.Next >= len(s.Items)) {
		return nil, fmt.Errorf("transition: log state position %d is outside its %d items", s.Next, len(s.Items))
	}
	if len(s.Items) > 0 && (s.StateDim == 0 || s.ActionDim == 0) {
		return nil, errors.New("transition: log state has items but no state or action length")
	}
	l := &Log{capacity: s.Capacity, next: s.Next, stateDim: s.StateDim, actionDim: s.ActionDim}
	for i, t := range s.Items {
		if err := l.validate(t); err != nil {
			return nil, fmt.Errorf("transition: log state item %d: %w", i, err)
		}
		if len(t.State) != s.StateDim || len(t.Action) != s.ActionDim {
			return nil, fmt.Errorf("transition: log state item %d has state %d and action %d, the log has %d and %d",
				i, len(t.State), len(t.Action), s.StateDim, s.ActionDim)
		}
		l.buf = append(l.buf, clone(t))
	}
	return l, nil
}
