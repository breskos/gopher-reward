# Soft actor-critic (SAC)

SAC learns a policy for continuous actions off-policy: from a replay buffer, like DQN, but with a stochastic policy and an entropy bonus. It keeps exploring while it learns, and the entropy weight (the temperature) is learned.

## Example

```go
e, _ := envs.NewPendulum(nil)
res, err := sac.Train(ctx, e, sac.Config{TotalSteps: 15_000, Seed: 1})
if err != nil {
	log.Fatal(err)
}
sum, _ := eval.Run(ctx, e, res.Policy(), eval.Config{Episodes: 20, Seed: 1001})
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
- **`CrossQ`:** no target networks. The Bellman target comes from the critics themselves. The paper normalizes the critics with batch normalization. With `BatchNorm` (v0.41, gopher-learn v0.21) the critics here do too; without it they use layer normalization, a deviation from the paper, and the results up to v0.40 below are for that variant. See [CrossQ with batch normalization](#crossq-with-batch-normalization).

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

**Gate status (before the CrossQ setting below):** not met. Neither TQC nor CrossQ was faster than SAC with the default settings, at one or at four updates per step, and the gate test for the variants was not written for that reason.

### CrossQ with Adam's first moment at 0.5 and 256 units

The CrossQ paper uses Adam with β₁ = 0.5 and wider critics. `sac.Config.Beta1` sets β₁ (default 0.9), and with `Beta1: 0.5` and `Hidden: []int{256, 256}` CrossQ on the pendulum changes its picture. The setting was chosen on the tuning seeds 11 to 16 and then measured on the fresh seeds 81 to 86 (one update per step, 25,000 steps, threshold −200). Here the steps are counted to the first point where the mean of the last five training episodes reaches −200; the tables above count the last ten, so their numbers are not comparable with these:

| Variant (tuning seeds 11 to 16) | Mean steps to −200 |
| --- | --- |
| SAC | 5,633 |
| CrossQ, default | 8,533 |
| CrossQ, β₁ 0.5 | 6,033 |
| CrossQ, β₁ 0.5, 256 units | 4,433 |
| TQC, 25 quantiles | 5,633 |
| TQC, β₁ 0.5, 256 units | 5,533 |

| Fresh seeds 81 to 86 | 81 | 82 | 83 | 84 | 85 | 86 | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAC | 5,600 | 5,400 | 6,400 | 5,000 | 5,200 | 6,000 | 5,600 |
| CrossQ, β₁ 0.5, 256 units | 4,000 | 6,000 | 4,000 | 3,800 | 4,600 | 6,000 | 4,733 |

CrossQ is faster on average by about 15 %, on four of the six seeds, slower on one and equal on one.

**Version 2 of the gate, not met.** Under method 2 ([gates](gates.md)), on the confirmation seeds 101 to 110 with 25,000 steps, CrossQ (β₁ 0.5, 256 units) needed a median of 4,600 steps to −200 and SAC 5,200; CrossQ was faster on six seeds, equal on two and slower on two. The probability that a CrossQ run is faster is 0.74 with a 95 % interval of [0.48, 0.95]; the gate asks for a lower end above 0.5, so it is not met. CrossQ is probably faster, but ten seeds do not show it at this level. The comparison itself is right: paired seed by seed, CrossQ needed 500 fewer steps on average (standard deviation 829, t ≈ −1.9), about 10 %, an effect that ten seeds cannot separate from noise. The paper's CrossQ normalizes with batch norm, which gopher-learn lacks; `sac` uses layer norm in its place, which is a likely reason the gain is smaller than published. The gate test is `TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum` (`sac/variants_gate_test.go`). It takes about 45 minutes when other runs share the machine, so it runs only in the full suite.

On the mountain car the same CrossQ setting solves the same seeds as SAC (seeds 11, 13, 14 and 15 in 50,000 steps). The first episode that reaches the flag comes at episode 10 on seed 13 instead of 12, and at the same episode on the other seeds. That is the same speed within the noise, not faster. The measure counts episodes, because the episodes differ in length; a step count per run was not taken, so the mountain car part of the gate is not decided.

TQC with the same optimizer and width does not gain on the pendulum (5,533 against 5,633 for SAC on the tuning seeds).

### CrossQ with batch normalization

`sac.Config.BatchNorm` (v0.41, gopher-learn v0.21) normalizes the critics of CrossQ with batch normalization, as the paper does, in place of layer normalization:

```go
bn := nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100_000} // the paper's batch renormalization
res, err := sac.Train(ctx, e, sac.Config{CrossQ: true, Beta1: 0.5, Hidden: []int{256, 256}, BatchNorm: &bn})
```

What an update does:

1. Each critic sees one batch of twice `BatchSize` rows: the pairs (s, a) of the sampled transitions, then the pairs (s′, a′), with a′ drawn from the current policy. Both halves share the statistics of that batch, which is the point of the method: the critic is never evaluated on (s′, a′) with statistics it was not trained with.
2. Before any critic changes, each critic's values of the (s′, a′) rows are taken with the statistics of that batch (`nn.Network.BatchInputGradients` with `nn.BatchStatistics`, which computes the same forward pass as training). The target of a row is `r + γ·(min over the critics − α·log π(a′|s′))`, held fixed.
3. Each critic trains on the squared error of its (s, a) rows (`TrainBatchGradients`). The (s′, a′) rows get no gradient, but they count in the statistics.
4. The actor reads the lowest critic with its running statistics, in evaluation mode, as in the paper.

Only with `CrossQ` and scalar critics; the actor is not normalized. A checkpoint keeps the gain, the shift, the running statistics and the count of the updates of every critic (in the gopher-learn format v3), and it is refused when the config normalizes otherwise.

The tests rebuild the critic update step by step from the method on copies of the critics, and the result must be the same bit for bit (`TestCrossQBatchNormCriticUpdateMatchesTheMethod`). They also check that the running mean is the step towards the mean of both halves, that a run repeats and resumes exactly from every checkpoint, and the refusals. Four deliberate faults were each caught: the gradient not doubled for the mean over n rows, the running statistics in place of the batch's for the target, the highest critic in place of the lowest, and a checkpoint resumed with another normalization.

**Version 3 of the gate, met.** Version 2 with one change: the critics use batch normalization with the paper's settings in place of layer normalization (β₁ 0.5 and 256-unit critics stay; the warm-up of 100,000 updates is not over within 25,000 steps, so the critics use plain batch normalization throughout). Declared before the run, on the fresh seeds 111 to 120, with no development run of this setting before. Steps until the mean of five training episodes reaches −200:

| Seed | 111 | 112 | 113 | 114 | 115 | 116 | 117 | 118 | 119 | 120 | Median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SAC | 5,800 | 6,000 | 5,800 | 6,800 | 6,200 | 5,600 | 5,000 | 4,600 | 4,800 | 4,800 | 5,700 |
| CrossQ, batch norm | 4,200 | 4,000 | 3,400 | 4,600 | 3,000 | 2,800 | 3,600 | 2,800 | 2,800 | 4,000 | 3,500 |

CrossQ is faster on every seed, by 800 to 3,200 steps (mean 2,020, about 36 %). The probability that a CrossQ run needs fewer steps is 0.99 [0.97, 1.00]; the gate asks for a lower end above 0.5. With layer normalization (version 2) the gain was about 10 % and not shown, so batch normalization is the part of the method that matters here. The test is `TestCrossQWithBatchNormIsFasterThanSACOnThePendulum` (`sac/variants_gate_test.go`).

**What the gate does not say.** It counts environment steps, not time. SAC here has its default 64-unit critics; CrossQ has 256-unit critics and evaluates a batch twice as large, so one update costs about 54 ms against 4 ms for SAC on this machine (with ten runs in parallel), and a CrossQ run takes about 22 minutes against 2. CrossQ pays off where environment steps are expensive, not where computing is. The paper's 2048-unit critics were not tried; at 512 units an update takes about 170 ms. The mountain car was not run with batch normalization.

## REDQ

`REDQ: true` turns on randomized ensembled double Q-learning: `Critics` scalar critics (default 10), each with a target network. For every sample of a minibatch, the target is the minimum over a random subset of `Subset` target critics (default 2), drawn anew per sample from the learner's random source. The policy follows the mean of all critics. REDQ pays off with many updates per step (`UpdatesPerStep`, 5 to 20 in the paper): the ensemble keeps the bias of the target low where two critics would overestimate.

```go
res, err := sac.Train(ctx, e, sac.Config{
	TotalSteps:     10000,
	REDQ:           true, // ten critics, subsets of two
	UpdatesPerStep: 5,
})
```

REDQ cannot be combined with `Quantiles` or `CrossQ`; `Subset` must be at most `Critics`. Checkpoints hold every critic and its target, and a resumed run is the same bit for bit (`TestREDQResumeMatchesUninterruptedRun`). With `REDQ` off, the twin critics and their random draws are unchanged.

| Development seeds 1 to 3, steps until five training episodes reach −200 | 1 | 2 | 3 |
| --- | --- | --- | --- |
| SAC, one update per step | 4,600 | 5,000 | 6,400 |
| REDQ, five updates per step | 2,600 | 2,800 | 3,200 |
| REDQ, ten updates per step | 2,800 | 2,600 | 3,000 |

Ten updates per step are not faster than five, at twice the cost, so the gate takes five. On the confirmation seeds 101 to 110 (gate `TestREDQGate`, method 2, 10,000 steps) REDQ with five updates per step reached −200 after a median of 3,100 steps (2,600 to 3,800), SAC after 5,200 (4,600 to 6,000); REDQ was faster on every seed, probability of improvement 1.00 [1.00, 1.00]. The gate is met. REDQ pays for it with about 25 times the critic work per environment step (ten critics, five updates), so it is the choice when environment steps are expensive, not compute.

## Not yet

- Only the pendulum is tested. SAC runs on any Box action space; no other continuous environment is checked yet.
- No parallel environments and no prioritized replay.
- The mountain car is solved on 3 of 5 seeds only, with the correlated warm-up and two updates per step. Seeds 4 and 5 stay in the policy of almost no force. Exploration that is state-dependent (gSDE) is the next thing to try; package `pg` has it since v0.37 ([exploration](exploration.md)), SAC does not.
- The log standard deviation is clamped to [−5, 2] with zero gradient outside, a fixed choice from the reference implementation.

See [the roadmap](../ROADMAP.md#v070--continuous-control-sac).
