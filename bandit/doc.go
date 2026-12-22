// Package bandit learns to choose actions from a context, one record at a
// time: the agent sees features x, picks an action, and learns from the reward
// of that action alone.
//
// Every learner keeps one linear model per action (ridge regression, see
// [Config]) and differs in how it explores:
//
//   - [EpsilonGreedy] picks the best action and explores at random with
//     probability epsilon,
//   - [LinUCB] picks the action with the highest upper confidence bound,
//   - [Thompson] draws the coefficients of every action from their posterior and
//     picks the best draw; its probabilities are computed exactly by quadrature.
//
// Every choice comes with the probability that the policy made it. Those
// probabilities are what [github.com/breskos/gopher-reward/ope] needs to judge
// a new policy on the logged data. Learners are not safe for concurrent use.
package bandit
