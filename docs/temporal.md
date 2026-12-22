# Temporal context: stacked observations

A policy that sees only the current observation cannot act on what came before. `env.Stack` gives it the last `k` observations, oldest first, concatenated. The wrapper is an ordinary environment, so every algorithm that takes an `env.Env` can use it.

## Example

```go
e, _ := envs.NewCartPole(nil)
stacked, err := env.Stack(e, 4) // the last four observations
if err != nil {
	log.Fatal(err)
}
res, err := dqn.Train(ctx, stacked, dqn.Config{TotalSteps: 80_000, Double: true, TargetTau: 0.01, LearningRate: 1e-3, Seed: 1})
```

## Behaviour

- After a reset the history is filled with the first observation, so the first steps do not see zeros.
- The observation space is the box of `k` copies of the inner bounds. The inner environment must have a Box observation space.
- A step returns the stacked observation; the rewards and the flags `Terminated` and `Truncated` are unchanged.

## Evidence

`dqn/recall_test.go` has a two-step task that needs memory: a bit is shown at the start, and the second step pays for matching it. On 400 greedy episodes, DQN scores 0.487 without stacking (chance) and 1.000 with the last two observations.

## Not yet

- **GRU and LSTM layers** (backpropagation through time on truncated sequences, and recurrent PPO). The roadmap adds them only if stacked observations are shown not to be enough. The memory test above is two steps long; a test that needs more memory than `k` would show that. This is the next step if such a test is written.
- Stacking has been verified with DQN only. Policy gradients take any environment and should work with a stacked one, but no test covers that yet.

See [the roadmap](../ROADMAP.md#v060--temporal-context-stacked-states-and-recurrent-policies).
