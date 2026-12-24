# TD3 and DDPG

`td3` trains a deterministic policy for continuous actions: twin critics whose smaller estimate forms the target, a policy that is updated less often than the critics (`PolicyDelay`), and target policy smoothing (Fujimoto et al., 2018).

```go
res, err := td3.Train(ctx, e, td3.Config{TotalSteps: 15000, Warmup: 1000, Seed: 1})
sum, err := eval.Run(ctx, e, td3.Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
```

`Config.DDPG` turns the three additions off: one critic, a policy update at every step, no smoothing. That is deep deterministic policy gradients (Lillicrap et al., 2016), the same code with a different configuration.

A runnable version with the same settings is in [examples/td3](../examples/td3): `go run ./examples/td3` prints the return of the deterministic policy.

## Results

Pendulum, seed 1, 15,000 steps, mean return over 20 deterministic episodes (random play is about −1200, SAC reaches about −177 in the same budget, see [docs/sac.md](sac.md)):

| Algorithm | Mean return |
| --- | --- |
| TD3 | −181 |
| DDPG (`DDPG: true`) | −178 |

The tests assert at least −300 for TD3 and −400 for DDPG.
