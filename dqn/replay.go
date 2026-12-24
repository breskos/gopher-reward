package dqn

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-reward/internal/sumtree"
	"github.com/breskos/gopher-reward/transition"
)

// replay is the replay buffer of the learner. Without priorities it is the
// transition.Log of the library, with uniform sampling. With priorities it is a
// ring buffer with a sum tree, which samples a transition with probability
// proportional to its priority (|TD error| + ε)^α, and corrects the bias of
// that sampling with importance weights (Schaul et al., 2016).
type replay struct {
	log *transition.Log
	// batch is the batch of the last sample from log, reused by the next one.
	batch []transition.Transition

	ring    []transition.Transition
	tree    *sumtree.Tree
	next    int
	count   int
	alpha   float64
	maxPrio float64
}

// priorityEpsilon keeps every transition sampleable, even with a zero error.
const priorityEpsilon = 1e-6

func newReplay(capacity int, prioritized bool, alpha float64) (*replay, error) {
	if !prioritized {
		l, err := transition.NewLog(capacity)
		if err != nil {
			return nil, err
		}
		return &replay{log: l}, nil
	}
	tree, err := sumtree.New(capacity)
	if err != nil {
		return nil, err
	}
	return &replay{ring: make([]transition.Transition, capacity), tree: tree, alpha: alpha, maxPrio: 1}, nil
}

// Len returns the number of stored transitions.
func (r *replay) Len() int {
	if r.log != nil {
		return r.log.Len()
	}
	return r.count
}

// append stores a transition. A new transition gets the largest priority seen,
// so that it is replayed at least once before its error is known.
func (r *replay) append(t transition.Transition) error {
	if r.log != nil {
		return r.log.Append(t)
	}
	if err := checkTransition(t); err != nil {
		return err
	}
	t.State = slices.Clone(t.State)
	t.NextState = slices.Clone(t.NextState)
	t.Action = slices.Clone(t.Action)
	r.ring[r.next] = t
	if err := r.tree.Set(r.next, math.Pow(r.maxPrio, r.alpha)); err != nil {
		return err
	}
	r.next = (r.next + 1) % len(r.ring)
	if r.count < len(r.ring) {
		r.count++
	}
	return nil
}

// sample draws n transitions. It returns their slots and, with priorities, the
// importance weights normalized so that the largest is one; without them the
// weights are all one.
func (r *replay) sample(rng *rand.Rand, n int, beta float64) ([]transition.Transition, []int, []float64, error) {
	if r.log != nil {
		batch, err := r.log.SampleInto(rng, r.batch, n)
		if err != nil {
			return nil, nil, nil, err
		}
		r.batch = batch
		w := make([]float64, len(batch))
		for i := range w {
			w[i] = 1
		}
		return batch, nil, w, nil
	}
	if r.count == 0 || n < 1 {
		return nil, nil, nil, errors.New("dqn: sample from an empty replay buffer; add transitions before sampling")
	}
	total := r.tree.Total()
	if !(total > 0) {
		return nil, nil, nil, errors.New("dqn: replay priorities sum to zero")
	}
	batch := make([]transition.Transition, n)
	slots := make([]int, n)
	w := make([]float64, n)
	// Stratified sampling: one draw from each of n equal parts of the total.
	seg := total / float64(n)
	maxW := 0.0
	for i := range n {
		u := (float64(i) + rng.Float64()) * seg
		slot := r.tree.Find(u)
		if slot >= r.count {
			slot = r.count - 1
		}
		slots[i] = slot
		batch[i] = r.ring[slot]
		prob := r.tree.Get(slot) / total
		w[i] = math.Pow(float64(r.count)*prob, -beta)
		maxW = math.Max(maxW, w[i])
	}
	for i := range w {
		w[i] /= maxW
	}
	return batch, slots, w, nil
}

// updatePriorities sets the priorities of the sampled slots from their errors.
func (r *replay) updatePriorities(slots []int, errs []float64) error {
	if r.log != nil {
		return nil
	}
	for i, slot := range slots {
		p := math.Pow(math.Abs(errs[i])+priorityEpsilon, r.alpha)
		if err := r.tree.Set(slot, p); err != nil {
			return fmt.Errorf("dqn: priority: %w", err)
		}
		r.maxPrio = math.Max(r.maxPrio, p)
	}
	return nil
}

// checkTransition rejects what the transition.Log would reject, so that the
// two buffers accept the same transitions.
func checkTransition(t transition.Transition) error {
	if len(t.Action) != 1 {
		return errors.New("dqn: transition needs one action, the index of the action taken")
	}
	for _, v := range t.State {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errors.New("dqn: non-finite state; replace NaN and infinite observations before the call")
		}
	}
	for _, v := range t.NextState {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errors.New("dqn: non-finite next state; replace NaN and infinite observations before the call")
		}
	}
	if math.IsNaN(t.Reward) || math.IsInf(t.Reward, 0) {
		return errors.New("dqn: non-finite reward; replace NaN and infinite rewards before the call")
	}
	return nil
}
