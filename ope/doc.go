// Package ope estimates how a new policy would have performed on data that an
// old policy collected: off-policy evaluation. A transition log of a bandit
// holds, for every step, the context, the action, its reward and the
// probability the logging policy gave that action. Importance weighting turns
// the log into an estimate for the new policy, so a policy can be checked before
// it goes live.
//
// Three estimators are provided, each with a 95 % bootstrap interval:
//
//   - [IPS], inverse propensity scoring: unbiased, but noisy when the policies
//     differ much,
//   - [SNIPS], the self-normalized version: biased in small samples, much less
//     variable,
//   - [DR], doubly robust: a reward model corrects the weighting, so the
//     estimate is right if either the model or the propensities are right.
//
// The estimators need overlap: the logging policy must give every action that
// the new policy may take a positive probability. A log made with a
// deterministic policy has none.
package ope
