# Soft actor-critic (SAC)

SAC learns a policy for continuous actions off-policy: from a replay buffer, like DQN, but with a stochastic policy and an entropy bonus. It keeps exploring while it learns, and the entropy weight (the temperature) is learned.

## Example

```go
e, _ := envs.NewPendulum(nil)
res, err := sac.Train(ctx, e, sac.Config{TotalSteps: 15_000, Seed: 1})
if err != nil {
	log.Fatal(err)
}
sum, _ := eval.Run(ctx, e, sac.Deterministic(res), eval.Config{Episodes: 20, Seed: 1001})
fmt.Println(sum.MeanReturn) // about -177 with seed 1
```

## What it contains

- **Squashed Gaussian policy.** The actor outputs a mean and a log standard deviation per action dimension. The action is `center + scale·tanh(u)` with `u = mean + σ·ε`, so it stays inside the action box. The log density includes the tanh correction.
- **Two critics and target critics.** The target takes the smaller of the two critics at the next state, minus the entropy term. The targets follow the critics with a soft update (`Tau`).
- **Reparameterized actor gradient.** The actor follows the gradient of `α·log π(a|s) − min Q(s, a)` through the sampled action, using the critic's gradient with respect to the action (`InputGradients`). The gradient is checked against a numerical derivative in the tests.
- **Learned temperature.** `Alpha: 0` learns the temperature so that the policy's entropy approaches `TargetEntropy` (default −dim). A positive `Alpha` fixes it.
- **Replay and bootstrapping.** A truncated episode is bootstrapped from its last observation; `Done` marks only termination.
- **Warm-up.** The first `Warmup` steps use uniformly random actions.

## Configuration

Zero values take the defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `Hidden` | `{64, 64}` | neurons of each hidden layer, ReLU |
| `Gamma` | 0.99 | discount factor |
| `Tau` | 0.005 | soft update of the target critics |
| `LearningRate` | 1e-3 | Adam step size |
| `BufferSize`, `BatchSize` | 100,000, 128 | replay buffer and minibatch |
| `Warmup` | 1000 | steps with random actions |
| `Alpha` | 0 (learned) | fixed temperature when positive |
| `TargetEntropy` | −dim | entropy the learned temperature aims for; zero means −dim |
| `MaxGradNorm` | 10 | gradient norm clipping per update |

## Results

Pendulum, 15,000 steps, deterministic policy over 20 episodes (random play is about −1200 per episode):

| Seed | Mean return |
| --- | --- |
| 1 | −177.4 |
| 2 | −178.0 |
| 3 | −182.5 |
| 4 | −176.5 |
| 5 | −177.4 |
| 6 | −174.7 |
| 7 | −175.9 |
| 8 | −176.6 |

The test checks seed 1 and requires at least −300.

## Not yet

- Only the pendulum is tested. SAC runs on any Box action space; no other continuous environment is checked yet.
- No parallel environments and no prioritized replay.
- The log standard deviation is clamped to [−5, 2] with zero gradient outside, a fixed choice from the reference implementation.

See [the roadmap](../ROADMAP.md#v070--continuous-control-sac).
