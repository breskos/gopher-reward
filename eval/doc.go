// Package eval runs policies on environments and measures them: return and
// length of episodes with a running mean, and the prequential reward of a
// stream, which is the reward an agent earns before it learns from each step.
//
// A [Policy] maps an observation to an action. Runs record their steps in a
// [transition.Log] when one is given, so the same data can train an agent or
// be judged off-policy later.
package eval
