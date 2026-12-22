# Bandits and off-policy evaluation

Three learners play a contextual bandit with a linear reward (four actions, three features, noisy rewards):

- epsilon-greedy with ε = 0.1,
- LinUCB,
- Thompson sampling.

Then an epsilon-greedy policy logs 20 000 decisions, and the Thompson policy, which has learned, is judged on that log without ever running it: SNIPS and DR with 95 % bootstrap intervals.

The example shows how to:

- create learners with `bandit.Config` and use `Act` and `Update`,
- log decisions as `transition.Transition` with their probabilities,
- estimate a policy's value with `ope.SNIPS` and `ope.DR`.

```
go run . -rounds 4000 -logged 20000
```

Expected output (the Thompson policy takes about ten seconds: each probability is estimated from 2000 posterior draws):

```
regret per round over the last 1000 rounds (0 is perfect):
  epsilon-greedy  0.0558
  linucb          0.0003
  thompson        0.0015

value of the Thompson policy from 20000 logged decisions of epsilon-greedy:
  SNIPS 0.595  95% [0.579, 0.612]  effective sample size 1479
  DR    0.583  95% [0.576, 0.589]
```

See [docs/bandits.md](../../docs/bandits.md) and [docs/ope.md](../../docs/ope.md).
