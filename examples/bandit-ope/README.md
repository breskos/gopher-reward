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

To evaluate the policy on the logged decisions of [gopher-reward-data](https://github.com/breskos/gopher-reward-data) instead of recording new ones, pass the file with `-log`. From the root of this repository, with gopher-reward-data checked out next to it:

```
go run ./examples/bandit-ope -log ../gopher-reward-data/examples/bandit-ope/logged.csv
```

Expected output (about three seconds on an Apple M-series CPU):

```
regret per round over the last 1000 rounds (0 is perfect):
  epsilon-greedy  0.0558
  linucb          0.0003
  thompson        0.0014

value of the Thompson policy from 20000 logged decisions of epsilon-greedy:
  SNIPS 0.596  95% [0.581, 0.613]  effective sample size 1474
  DR    0.584  95% [0.577, 0.590]
```

See [docs/bandits.md](../../docs/bandits.md) and [docs/ope.md](../../docs/ope.md).
