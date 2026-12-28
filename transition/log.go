package transition

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
)

// Transition is one step of an agent in an environment.
type Transition struct {
	// State is the observation before the step.
	State []float64 `json:"state"`
	// Action is the action taken in State.
	Action []float64 `json:"action"`
	// Reward is the reward of the step.
	Reward float64 `json:"reward"`
	// NextState is the observation after the step.
	NextState []float64 `json:"next_state"`
	// Done reports that the episode ended with this step.
	Done bool `json:"done"`
	// Probability is the probability of Action under the policy that chose it,
	// in (0, 1]. A deterministic policy records 1.
	Probability float64 `json:"probability"`
	// Cost is the cost of the step, for constrained learning (see sac.Constraint).
	// Zero when the environment reports no cost.
	Cost float64 `json:"cost,omitempty"`
	// Costs holds every cost of the step when the environment reports several
	// (see sac.Config.Constraints); Cost is the first of them. Nil otherwise.
	Costs []float64 `json:"costs,omitempty"`
}

// Log is a bounded log of transitions, the most recent ones are kept. Appending
// and sampling may be done from many goroutines at once. Every transition is
// copied on the way in and out, so the caller may reuse its slices.
//
// All transitions of a log must have the same state and action lengths, which
// is the length of the first one appended.
type Log struct {
	mu        sync.RWMutex
	capacity  int
	buf       []Transition
	next      int // position of the oldest transition once the buffer is full
	stateDim  int
	actionDim int
}

// NewLog returns an empty log that keeps the last capacity transitions. It
// returns an error if capacity is not positive.
func NewLog(capacity int) (*Log, error) {
	if capacity < 1 {
		return nil, fmt.Errorf("transition: capacity must be at least 1, got %d; it is the number of transitions the log keeps, the oldest go first", capacity)
	}
	return &Log{capacity: capacity}, nil
}

// Capacity returns the maximum number of transitions the log keeps.
func (l *Log) Capacity() int { return l.capacity }

// Len returns the number of transitions in the log.
func (l *Log) Len() int {
	l.mu.RLock()
	defer l.mu.RUnlock()
	return len(l.buf)
}

// Append adds t to the log. When the log is full, the oldest transition is
// dropped. It returns an error, and leaves the log unchanged, if t is invalid
// or does not match the lengths of the log.
//
// Once the log is full, t is copied into the storage of the transition it
// replaces, so a full log appends without allocating.
func (l *Log) Append(t Transition) error {
	if err := l.validate(t); err != nil {
		return err
	}

	l.mu.Lock()
	defer l.mu.Unlock()
	if l.stateDim == 0 {
		l.stateDim = len(t.State)
		l.actionDim = len(t.Action)
	}
	if len(t.State) != l.stateDim || len(t.Action) != l.actionDim {
		return fmt.Errorf("transition: lengths of state %d and action %d differ from the log's %d and %d",
			len(t.State), len(t.Action), l.stateDim, l.actionDim)
	}
	if len(l.buf) < l.capacity {
		l.buf = append(l.buf, clone(t))
		return nil
	}
	// Every way out of the log copies, so the oldest transition's slices are the
	// log's own and can take the new values.
	old := l.buf[l.next]
	c := t
	c.State = append(old.State[:0], t.State...)
	c.Action = append(old.Action[:0], t.Action...)
	c.NextState = append(old.NextState[:0], t.NextState...)
	if t.Costs != nil {
		c.Costs = append(old.Costs[:0], t.Costs...)
	}
	l.buf[l.next] = c
	l.next = (l.next + 1) % l.capacity
	return nil
}

// Snapshot returns a copy of all transitions, oldest first.
func (l *Log) Snapshot() []Transition {
	l.mu.RLock()
	defer l.mu.RUnlock()
	out := make([]Transition, 0, len(l.buf))
	out = append(out, l.buf[l.next:]...)
	out = append(out, l.buf[:l.next]...)
	for i := range out {
		out[i] = clone(out[i])
	}
	return out
}

// Sample returns n transitions drawn uniformly at random with replacement, using
// rng. It returns an error if the log is empty or n is not positive.
func (l *Log) Sample(rng *rand.Rand, n int) ([]Transition, error) {
	if n < 1 {
		return nil, fmt.Errorf("transition: Sample needs n >= 1, got %d; draw at least one transition", n)
	}
	if rng == nil {
		return nil, errors.New("transition: Sample needs a random source; pass a seeded *rand.Rand so the draws are reproducible")
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	if len(l.buf) == 0 {
		return nil, errors.New("transition: Sample on an empty log; append transitions before sampling")
	}
	out := make([]Transition, n)
	for i := range out {
		out[i] = clone(l.buf[rng.IntN(len(l.buf))])
	}
	return out, nil
}

// SampleInto draws n transitions like Sample, into dst. The slices of dst that
// have room are reused, so a loop that samples the same batch size every step
// allocates nothing after the first call. It returns the batch: dst, grown when
// its capacity is too small. The batch shares no memory with the log.
func (l *Log) SampleInto(rng *rand.Rand, dst []Transition, n int) ([]Transition, error) {
	if n < 1 {
		return nil, fmt.Errorf("transition: Sample needs n >= 1, got %d; draw at least one transition", n)
	}
	if rng == nil {
		return nil, errors.New("transition: Sample needs a random source; pass a seeded *rand.Rand so the draws are reproducible")
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	if len(l.buf) == 0 {
		return nil, errors.New("transition: Sample on an empty log; append transitions before sampling")
	}
	out := dst
	if cap(out) < n {
		out = make([]Transition, n)
	} else {
		out = out[:n]
	}
	for i := range out {
		src := &l.buf[rng.IntN(len(l.buf))]
		t := *src
		t.State = append(out[i].State[:0], src.State...)
		t.Action = append(out[i].Action[:0], src.Action...)
		t.NextState = append(out[i].NextState[:0], src.NextState...)
		if src.Costs != nil {
			t.Costs = append(out[i].Costs[:0], src.Costs...)
		}
		out[i] = t
	}
	return out, nil
}

// validate checks the values of t without touching the log.
func (l *Log) validate(t Transition) error {
	if len(t.State) == 0 || len(t.NextState) != len(t.State) {
		return fmt.Errorf("transition: state has %d elements and next state %d; both must be equal and not empty",
			len(t.State), len(t.NextState))
	}
	if len(t.Action) == 0 {
		return errors.New("transition: action is empty; give the action index or the action vector")
	}
	if err := checkFinite("state", t.State); err != nil {
		return err
	}
	if err := checkFinite("next state", t.NextState); err != nil {
		return err
	}
	if err := checkFinite("action", t.Action); err != nil {
		return err
	}
	if !finite(t.Reward) {
		return fmt.Errorf("transition: reward %v is not finite; replace NaN and infinite rewards before logging", t.Reward)
	}
	if err := checkFinite("costs", t.Costs); err != nil {
		return err
	}
	if !(t.Probability > 0 && t.Probability <= 1) {
		return fmt.Errorf("transition: probability %v must be in (0, 1]; it is the probability with which the logging policy chose the action", t.Probability)
	}
	return nil
}

func checkFinite(name string, v []float64) error {
	for i, x := range v {
		if !finite(x) {
			return fmt.Errorf("transition: %s element %d is not finite: %v", name, i, x)
		}
	}
	return nil
}

func clone(t Transition) Transition {
	t.State = slices.Clone(t.State)
	t.Action = slices.Clone(t.Action)
	t.NextState = slices.Clone(t.NextState)
	t.Costs = slices.Clone(t.Costs)
	return t
}

func finite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}
