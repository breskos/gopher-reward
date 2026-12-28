package dqn

import "github.com/breskos/gopher-reward/eval"

// Policy returns the policy to deploy, in the form eval.Run takes: the action
// with the largest Q-value, only among the allowed actions when the run had an
// ActionMask. It is Greedy or MaskedGreedy of Q, or of Categorical after a run
// with Atoms.
func (r *Result) Policy() eval.Policy {
	v := r.values()
	if r.mask != nil {
		return MaskedGreedy(v, r.mask)
	}
	return Greedy(v)
}

// Policy returns the policy to deploy: the choice with the largest Q-value in
// every dimension, only among the allowed choices when the run had an
// ActionMask. It is BranchGreedy or MaskedBranchGreedy of Q.
func (r *BranchResult) Policy() eval.Policy {
	if r.mask != nil {
		return MaskedBranchGreedy(r.Q, r.Sizes, r.mask)
	}
	return BranchGreedy(r.Q, r.Sizes)
}

// values returns the value function of the result: Categorical after a run with
// Atoms, Q otherwise.
func (r *Result) values() Values {
	if r.Categorical != nil {
		return r.Categorical
	}
	return r.Q
}
