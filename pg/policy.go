package pg

import (
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// Policy returns the policy to deploy, in the form eval.Run takes: the most
// probable action for a discrete action space (only among the allowed actions
// when the run had an ActionMask), the mean clipped to the box for a Box, and
// the most probable choice of every dimension for a multi-discrete space (also
// only among the allowed ones with a mask). It is Greedy, MaskedGreedy, Mean,
// MultiGreedy or MaskedMultiGreedy of the actor, chosen by the
// action space of the run.
func (r *Result) Policy() eval.Policy {
	switch sp := r.space.(type) {
	case space.Box:
		return Mean(r.Actor, sp)
	case space.MultiDiscrete:
		if r.mask != nil {
			return MaskedMultiGreedy(r.Actor, sp.Sizes(), r.mask)
		}
		return MultiGreedy(r.Actor, sp.Sizes())
	}
	if r.mask != nil {
		return MaskedGreedy(r.Actor, r.mask)
	}
	return Greedy(r.Actor)
}
