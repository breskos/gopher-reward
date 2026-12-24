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

- **`WarmupCorrelation`:** the warm-up actions are correlated in time (ρ between 0 and 1). Uniform independent actions never reach the flag of the mountain car, correlated ones do about one time in eight. Zero keeps the uniform actions.
- **`UpdatesPerStep`:** gradient updates after every environment step. The default is 1.

The quantile loss is checked against finite differences (`sac/ensemble_test.go`). Seeded runs are reproducible, and the variants learn the pendulum.

### Measured

Five seeds per variant. The steps are the environment steps until the mean of the last ten returns reaches the threshold; "not reached" means the run never reached it within its budget.

**Pendulum**, 25,000 steps, defaults (one update per step), threshold −200:

| Variant | Steps to −200 (seeds 1 to 5) | Mean |
| --- | --- | --- |
| SAC (twin critics) | 5,400, 6,000, 9,000, 5,400, 7,600 | 6,680 |
| TQC (5 critics, 25 quantiles) | 5,400, 6,200, 7,600, 5,400, 8,400 | 6,600 |
| CrossQ | 5,600, 9,600, 10,800, 7,600, 8,800 | 8,480 |

**Mountain car**, 50,000 steps, threshold 90, `WarmupCorrelation` 0.7 with a 5,000-step warm-up, `UpdatesPerStep` 2:

| Variant | Steps to 90 (seeds 1 to 5) | Solved |
| --- | --- | --- |
| SAC | 9,093, 10,588, 10,188, not reached, not reached | 3 of 5 |
| TQC | 12,610, 15,060, 13,687, not reached, not reached | 3 of 5 |
| CrossQ | 11,015, 8,718, 9,144, not reached, not reached | 3 of 5 |

On the pendulum the variants are indistinguishable: the seed-to-seed spread is larger than the gaps between the means. On the mountain car the three variants solve the same seeds; CrossQ is about as fast as SAC, TQC is slower. Seeds 4 and 5 stay in the policy that applies almost no force, with and without more training: 100,000 steps did not change them.

The v0.16 gate asks for the same return as SAC in fewer steps. It is not met: neither TQC nor CrossQ is faster than SAC on either environment.

### More updates per step: tuning seeds 11 to 16

The variants are meant for sample efficiency, which is clearest with more gradient updates per environment step. The same pendulum runs were repeated with one and with four updates per step, on the tuning seeds 11 to 16 (25,000 steps, threshold −200, steps to the threshold):

| Updates per step | Variant | Steps to −200 (seeds 11 to 16) | Mean |
| --- | --- | --- | --- |
| 1 | SAC | 8,800, 5,800, 9,600, 5,800, 6,400, 6,800 | 7,200 |
| 1 | TQC | 8,600, 5,800, 7,600, 5,800, 6,600, 10,000 | 7,400 |
| 1 | CrossQ | 8,000, 8,400, 17,800, 9,000, 14,200, 9,400 | 11,133 |
| 4 | SAC | 3,600, 3,600, 4,400, 4,200, 4,400, 3,800 | 4,000 |
| 4 | TQC | 5,600, 3,800, 5,600, 4,200, 4,400, 3,800 | 4,566 |
| 4 | CrossQ | 4,200, 4,600, 6,600, 4,200, 5,200, 4,000 | 4,800 |

At four updates per step all three reach the threshold on every seed, and none is faster than SAC. CrossQ with layer normalization is the slowest at one update per step. The paper's CrossQ uses batch normalization, which gopher-learn does not have, so this is the variant's known deviation and a plausible cause; it is not confirmed.

**Gate status.** The v0.16 gate is not met. Neither TQC nor CrossQ reaches the return of SAC in fewer steps on the pendulum, at one or at four updates per step, and on the mountain car the variants solve the same three of five seeds as SAC, not faster (see the table above). The gate test for the variants is not in the suite, because the claim it would test is negative: it would fail. The measurements above are the record. Options that remain open: batch normalization in gopher-learn for CrossQ, and a check of TQC with other quantile and drop settings on the mountain car.

## Not yet

- Only the pendulum is tested. SAC runs on any Box action space; no other continuous environment is checked yet.
- No parallel environments and no prioritized replay.
- The mountain car is solved on 3 of 5 seeds only, with the correlated warm-up and two updates per step. Seeds 4 and 5 stay in the policy of almost no force. Exploration that is state-dependent (gSDE) is the next thing to try.
- The log standard deviation is clamped to [−5, 2] with zero gradient outside, a fixed choice from the reference implementation.

See [the roadmap](../ROADMAP.md#v070--continuous-control-sac).
