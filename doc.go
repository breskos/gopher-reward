/*
Package reward is the reward part of gopher-reward: reward functions as tested
building blocks, for reinforcement learning in pure Go for agents that keep
learning inside a Go service.

A [Reward] scores a transition as a number. What counts as good lives in one
place: a weighted [Sum] of named terms (its [Sum.Breakdown] shows which term
drives the reward), penalties for limits ([NewLimit], [NewForbid]), clipping
([NewClip]), running normalization ([Normalizer]) and potential-based shaping
([NewShaping]), which speeds up learning without changing which policy is best.
Environments take a Reward, so the same function is used in tests and in
production.

gopher-reward has a stable API since v1.0.0: minor and patch versions do not
break it, and the formats v1.0.0 writes stay readable. The [roadmap] says what
works, with the gate behind each claim.
The networks come from [github.com/breskos/gopher-learn]; like it,
gopher-reward needs no cgo and nothing outside the standard library and
gopher-learn.

[roadmap]: https://github.com/breskos/gopher-reward/blob/main/ROADMAP.md
*/
package reward
