# Off-policy evaluation

Off-policy evaluation estimates how a new policy would have performed on data that an old policy collected. A transition log of a bandit contains, for every step, the context, the action, its reward and the probability the logging policy gave that action. The `ope` package turns such a log into an estimate for a target policy, so a policy can be checked before it goes live.

```go
target := func(x []float64) []float64 { // probability of every action in x
	p, _ := learner.Probabilities(x)
	return p
}

model, err := ope.FitRewardModel(data, actions, 1e-3) // reward model for DR
if err != nil {
	return err
}
e, err := ope.SNIPS(data, target, ope.Options{Seed: 1})
if err != nil {
	return err
}
fmt.Printf("%.3f [%.3f, %.3f], effective sample size %.0f\n", e.Value, e.Low, e.High, e.ESS)
```

## Estimators

With importance weights `w = π(a|x) / μ(a|x)`, where `π` is the target and `μ` the logged probability:

| Estimator | Value | Property |
| --- | --- | --- |
| `IPS` | mean of `w·r` | unbiased, high variance when the policies differ |
| `SNIPS` | `Σ w·r / Σ w` | biased in small samples, much less variable |
| `DR` | mean of `Σₐ π(a|x)·q̂(x,a) + w·(r - q̂(x,a))` | right if the reward model `q̂` or the propensities are right |

Every estimate comes with a 95 % percentile bootstrap interval (1000 resamples by default, reproducible through `Options.Seed`). `Estimate.ESS` is the effective sample size `(Σw)²/Σw²`: it is `N` when the policies agree and small when a few records carry the weight.

`Options.MaxWeight` clips the weights. That lowers the variance and biases the estimate towards the logging policy.

## Requirements

- **Overlap.** The logging policy must give every action that the target may take a positive probability. A deterministic log, such as LinUCB's, has none for the actions it did not play. The estimators return an error when no record matches the target at all, and a small ESS warns of weak overlap.
- **Correct propensities.** `Transition.Probability` must be the probability the logging policy gave the action. Wrong propensities bias IPS and SNIPS; DR is protected by an accurate reward model.
- **Targets are distributions.** A target policy returns a probability for every action; the vector must sum to one.

## Tests

Logs are generated from a known contextual bandit, so the true value of every target policy is known (by Monte Carlo over four hundred thousand contexts). The tests check that:

- the estimates are within three standard errors of the true values,
- the 95 % intervals contain the truth in at least 80 % of sixty independent logs (about 92 to 97 % in practice),
- the best, uniform and worst policies are separated by their intervals,
- DR stays right with an exact reward model even when every logged probability is wrong, while IPS does not,
- the effective sample size falls for targets that move away from the logger, and clipping raises it,
- a target without any overlap is an error.

## Example

[examples/bandit-ope](../examples/bandit-ope) logs an epsilon-greedy policy and evaluates a Thompson sampling policy on that log, without running it.
