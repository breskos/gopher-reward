/*
Package reward is reinforcement learning in pure Go for agents that keep
learning inside a Go service: they choose actions, receive rewards that may
arrive later, notice when the world changes and go live with a new policy
only after it was checked on the data the old one collected.

gopher-reward is in an early stage: this package only documents the project
so far. The [roadmap] lists what each version adds, starting with
environments, reward functions and a log of transitions in v0.1.0, followed by
contextual bandits with off-policy evaluation, policy gradients (PPO) and an
agent for production.

The networks come from [github.com/breskos/gopher-learn], which also
provides drift detection, evaluation and the persistence of networks. Like
gopher-learn, gopher-reward needs no cgo and nothing outside the standard
library and gopher-learn.

[roadmap]: https://github.com/breskos/gopher-reward/blob/main/ROADMAP.md
*/
package reward
