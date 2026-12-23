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

## Variants: TQC and CrossQ

Two options change the critics. Both are off by default, and the classic twin critics stay bit for bit the same.

- **`Quantiles`, `Critics`, `Drop` (TQC):** each critic outputs `Quantiles` values of its return distribution. The target pools the quantiles of all critics, drops the largest `Drop` values of each critic, and trains every critic by quantile Huber regression. The policy follows the mean over all quantiles. `Critics` defaults to 5, `Drop` to 2.
- **`CrossQ`:** no target networks. The Bellman target comes from the critics themselves. The paper normalizes the critics with batch normalization; gopher-learn has only layer normalization, so the critics here use layer normalization. This is a deviation from the paper, and the results below are for this variant.

```go
res, err := sac.Train(ctx, e, sac.Config{
	TotalSteps: 25000,
	Quantiles:  25, Critics: 5, Drop: 2, // TQC
})
```

The quantile loss is checked against finite differences (`sac/ensemble_test.go`). Seeded runs are reproducible, and the variants learn the pendulum.

### Measured

Pendulum, 25,000 steps, Warmup 1,000, three seeds. The steps are the environment steps until the mean of the last ten returns reaches −200. The last-ten mean is the return at the end of the run.

| Variant | Steps to −200 (seeds 1, 2, 3) | Mean | Last-ten mean (seeds 1, 2, 3) | Time per run |
| --- | --- | --- | --- | --- |
| SAC (twin critics) | 5,400, 6,000, 9,000 | 6,800 | −147.5, −121.9, −138.9 | about 60 s |
| TQC (5 critics, 25 quantiles) | 5,400, 6,200, 7,600 | 6,400 | −147.5, −121.6, −129.2 | about 200 s |
| CrossQ | 5,600, 9,600, 10,800 | 8,700 | −147.9, −122.8, −133.5 | about 70 s |

On the pendulum the variants are indistinguishable at this budget: the seed-to-seed spread is larger than the gaps between the means. After 25,000 steps, the episodes of all three variants settle around −127 to −130.

Mountain car (continuous, 50,000 steps, three seeds): none of the variants leaves the policy of almost no force. Every run ends with last-ten returns of about −0.8, so the mountain car does not show whether TQC or CrossQ helps. Exploration there needs its own treatment before a comparison means anything.

The v0.16 gate asks for the same return as SAC in fewer steps on both environments over several seeds. It is not met yet: the pendulum shows no difference, and the mountain car is not solved by any variant.

## Not yet

- Only the pendulum is tested. SAC runs on any Box action space; no other continuous environment is checked yet.
- No parallel environments and no prioritized replay.
- The mountain car is not solved by SAC, TQC or CrossQ at 50,000 steps; a comparison there needs better exploration first.
- The log standard deviation is clamped to [−5, 2] with zero gradient outside, a fixed choice from the reference implementation.

See [the roadmap](../ROADMAP.md#v070--continuous-control-sac).
