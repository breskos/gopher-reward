# Bandits

A bandit learner chooses an action for a context, sees the reward of that action only, and learns from it. Each learner keeps one linear model per action, a ridge regression that is updated one record at a time, and differs in how it explores.

```go
cfg := bandit.Config{Actions: 4, Dim: 3, Seed: 42}

l, err := bandit.NewLinUCB(cfg, 0.5) // or NewEpsilonGreedy(cfg, 0.1), NewThompson(cfg, 1)
if err != nil {
	return err
}

c, err := l.Act(x) // x: the context, 3 features
if err != nil {
	return err
}
// ... apply c.Action, observe reward r ...
if err := l.Update(x, c.Action, r); err != nil {
	return err
}
```

`Act` returns the action together with `Probability`, the probability the policy gave it. Those probabilities are what [off-policy evaluation](ope.md) needs. `Probabilities(x)` returns the whole distribution of the policy in a context.

Add a constant feature to the context to learn an intercept. `Config.Lambda` is the ridge regularization (default 1): a larger value makes the models trust the data less.

## Learners

| Learner | Choice | Probability of the chosen action | Explores by |
| --- | --- | --- | --- |
| `EpsilonGreedy(cfg, ε)` | best predicted reward, with probability ε a uniform random action | `(1-ε)·[greedy] + ε/K` (closed form) | random actions |
| `LinUCB(cfg, α)` | highest `θ_aᵀx + α·√(xᵀA_a⁻¹x)` | 1 for the chosen action, 0 otherwise | the width of the confidence bound |
| `Thompson(cfg, s)` | best of one draw per action from `N(θ_a, s²·A_a⁻¹)` | exact, by quadrature (see below) | posterior sampling |

`A_a = λI + Σ x xᵀ` over the records of action `a`, `θ_a = A_a⁻¹ Σ r x`. The inverse is updated with the Sherman-Morrison formula in O(d²) per record.

**Notes on the logging probabilities.** LinUCB is deterministic: a log made with it has no overlap, and off-policy evaluation cannot judge other policies on it. Use epsilon-greedy or Thompson sampling when the log will be evaluated later. Thompson's probabilities are exact up to the quadrature (about 1e-9), deterministic and cost about 60 µs per context with four actions. Each action's score in a context is a normal variable with mean `θ_aᵀx` and standard deviation `s·√(xᵀA_a⁻¹x)`. Because the scores of different actions are independent, the probability that action `a` wins is the one-dimensional integral `∫ φ_a(s) ∏_{b≠a} Φ_b(s) ds`, which is evaluated by Simpson's rule on a grid of 400 intervals. Every probability is at least 1e-12, so no logged propensity is zero.

Learners are not safe for concurrent use; the production agent of v0.5 will take care of that.

## Quality

The tests play every learner against a contextual bandit with a linear reward (four actions, three features, noise 0.1) for 4000 rounds. Over the last 1000 rounds, LinUCB and Thompson sampling have a mean regret below 0.02, epsilon-greedy with ε = 0.1 stays near its exploration floor of 0.1 times the regret of a random policy, and the regret falls as the models learn. Linear algebra is checked against a direct matrix inversion after 500 updates.

## Example

[examples/bandit-ope](../examples/bandit-ope) plays the three learners and then evaluates the learned policy on a log of another policy.
