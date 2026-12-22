// Package transition records what happened: a [Transition] is one step of an
// agent, (state, action, reward, next state, done) and the probability of the
// action under the policy that chose it. A [Log] keeps the most recent
// transitions of many goroutines in bounded memory, samples batches for
// training and is saved as versioned JSON, which is validated when it is read.
//
// The probability is what off-policy evaluation needs to judge a new policy on
// the data an old one collected.
package transition
