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

## Sequential estimates

The estimators above judge one decision per record. When an action changes the states that follow, the importance weights of a whole episode multiply and the later rewards count as well. For that case the package has estimators over episodes, in the same file [`ope/sequential.go`](../ope/sequential.go).

An episode is a run of logged transitions that ends at a transition with `Done` set. [`ope.Episodes`](../ope/sequential.go) splits a log and counts the transitions at its end that do not finish an episode; those are left out.

| Function | What it estimates | Needs |
| --- | --- | --- |
| `PDIS` | discounted return, each reward weighted by the product of the ratios up to its step | the logged probabilities |
| `SelfNormalized` | the same returns divided by the sum of the episode weights | the logged probabilities |
| `SequentialDR` | the doubly robust recursion over the steps of each episode | the logged probabilities and a Q-function |
| `DirectMethod` | the Q-function's value of the target policy in the first state, averaged over episodes | a Q-function |
| `FQE` | fits the Q-function of the target policy on the log | the target policy and the log |

`SeqOptions` holds the discount `Gamma` (zero means 1), a clip for the per-step ratios and the bootstrap over episodes. `FQE` takes an `FQEConfig` with the network size, the number of fitted iterations and the optimizer settings. A Q-function returns an error when it is given a state of the wrong size, and the estimators return that error.

```go
q, err := ope.FQE(ctx, log, target, ope.FQEConfig{Gamma: 0.99, Seed: 1})
if err != nil {
	return err
}
est, err := ope.SequentialDR(log, target, q, ope.SeqOptions{Gamma: 0.99, Seed: 1})
if err != nil {
	return err
}
fmt.Printf("%.2f [%.2f, %.2f] over %d episodes\n", est.Value, est.Low, est.High, est.N)
```

`Estimate.N` counts episodes here, not transitions. The interval resamples episodes, because the steps of an episode are not independent.

### Gate

On a tabular chain with a known value, over 50 independent logs of 100 episodes (`TestSequentialEstimatorsOnTheChainGate`, skipped under `-short`):

| Estimator | Mean over 50 logs | True value | Difference |
| --- | --- | --- | --- |
| PDIS | 0.600 | 0.619 | −0.019 |
| Self-normalized | 0.627 | 0.619 | +0.008 |
| Sequential DR | 0.620 | 0.619 | +0.001 |
| FQE, direct method | 0.619 | 0.619 | −0.001 |

The gate asks for a difference below 0.05 for the first three and below 5 % for the FQE estimate, and for PDIS to stay within three standard errors. All hold.

Version 2 of the gate, under method 2 ([gates](gates.md)), repeats this on ten seeds (101 to 110), each with its own 50 logs, and judges each clause by the IQM and a share of 70 % of the seeds. All clauses are met. PDIS, the estimator with the largest variance, meets its 0.05 only at the margin (IQM 0.032, seven of ten seeds); self-normalized IS (0.004), sequential DR (0.003) and the FQE estimate (0.001) meet it on every seed.

### Not included

- A sequential guardrail in `agent`. The agent records one decision per event, so its guardrail stays one-step. The sequential estimators judge candidate policies on logged episodes offline.
- Infinite-horizon estimators without episode boundaries.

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
