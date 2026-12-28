# Neural bandits (NeuralUCB and the neural-linear model)

Ten candidates per round, each described by three features; the reward is a bump in feature space, which no linear model of the features fits. The neural-linear model (`bandit.NewNeuralLinear`) and NeuralUCB (`bandit.NewNeuralUCB`, the bound on the gradient of all weights) play 3,000 rounds each, and the example prints the share of the oracle's reward each earns.

Run it with `go run ./examples/neural-bandit`; it takes a few seconds. The guide is [docs/bandits.md](../../docs/bandits.md#actions-described-by-features).

Output (seed 1):

```text
neural-linear share of the oracle's reward: 0.974 over 3,000 rounds, 0.999 over the last 500
NeuralUCB     share of the oracle's reward: 0.920 over 3,000 rounds, 0.998 over the last 500
```

Both find the best candidates by the end. Over all rounds the neural-linear model earns more: its linear head learns from every reward, while the mean of NeuralUCB changes only when the network trains.
