// Package envs provides seeded environments whose best policy is known, for
// tests and for trying out agents: cart-pole, multi-armed and contextual
// bandits, a chain with a delayed reward and bandits whose reward changes at a
// known step.
//
// Every environment takes a [reward.Reward] that scores its steps; nil selects
// the default reward of the environment. The environment fills
// [reward.Context.Outcome] with the value it drew, so a custom reward can use
// it. Given the same seed, Reset and Step produce the same episodes.
//
// The environments return the observation and action spaces of
// [github.com/breskos/gopher-reward/space]; a discrete observation is passed as
// the index of a state, so [space.Discrete.Encode] gives the one-hot vector a
// network sees.
package envs

import (
	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
)

var (
	_ env.Env = (*CartPole)(nil)
	_ env.Env = (*Bandit)(nil)
	_ env.Env = (*ContextualBandit)(nil)
	_ env.Env = (*Chain)(nil)
)

// orDefault returns r, or def if r is nil.
func orDefault(r reward.Reward, def reward.Reward) reward.Reward {
	if r == nil {
		return def
	}
	return r
}
