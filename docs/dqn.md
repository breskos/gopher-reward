# Deep Q-learning (DQN)

DQN learns the value of every action in every state, `Q(s, a)`, with a network, and acts greedily on it. It learns from a replay buffer: transitions are stored and sampled again and again, so old experience is reused, which policy gradients (on-policy) cannot do.

## Example

```go
e, _ := envs.NewCartPole(nil)
res, err := dqn.Train(ctx, e, dqn.Config{
	TotalSteps: 80_000,
	Double:     true,      // Double DQN
	Tau:  0.01,      // the target network follows slowly
	LearningRate: 1e-3,
	Seed:       1,
})
if err != nil {
	log.Fatal(err)
}
sum, _ := eval.Run(ctx, e, dqn.Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
fmt.Println(sum.MeanReturn) // 500 for cart-pole with seed 1
```

## What it contains

- **Replay buffer:** a `transition.Log`, so the transitions are the same ones the evaluation and the off-policy estimators read. It is safe for concurrent use and keeps the most recent `BufferSize` transitions.
- **Target network:** a copy of the network that the updates do not change directly. `TargetEvery` copies the online network every this many updates; `Tau` moves the target a share towards it after every update (a soft update, as in DDPG and SAC).
- **Double DQN:** with `Double`, the next action is chosen by the online network and evaluated by the target network. This removes the upward bias of the plain maximum over noisy estimates. `dqn.Targets` computes the target with both rules.
- **Loss:** the error of the Q-value of the action taken. By default the squared error; with `Huber` set to a positive threshold, the gradient is clipped beyond it. On cart-pole the squared error learned better than every threshold tried (see Results).
- **Update:** the gradient of the loss on the Q-value of the taken action, given to gopher-learn as `nn.Network.TrainBatchGradient`; the other actions get no gradient.
- **Exploration:** ε-greedy with ε decaying linearly from `EpsilonStart` to `EpsilonEnd` over `EpsilonSteps`.

A truncated episode (a time limit) is bootstrapped from its last observation: `Done` in the transition marks only termination.

## Configuration

Zero values take the defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `Hidden` | `{64, 64}` | neurons of each hidden layer, ReLU |
| `Gamma` | 0.99 | discount factor |
| `LearningRate` | 1e-3 | Adam step size |
| `BufferSize`, `BatchSize` | 50,000, 64 | replay buffer and minibatch |
| `Warmup` | 1000 | steps before the first update |
| `TargetEvery` | 500 | hard copy of the target network every this many updates |
| `Tau` | 0 | soft update per step instead of the hard copy |
| `Double` | false | Double DQN |
| `Huber` | 0 | threshold of the Huber loss; 0 (default) and negative values give the squared error |
| `EpsilonStart`, `EpsilonEnd`, `EpsilonSteps` | 1, 0.05, 10,000 | exploration schedule |
| `MaxGradNorm` | 10 | gradient norm clipping per update |
| `KeepBest` | false | return the best checkpoint instead of the last network (see below) |
| `CheckEvery`, `CheckEpisodes` | 5,000, 10 | steps between two checks and episodes per check, with `KeepBest` |
| `CheckEnv` | nil | a fresh environment for the checks; required with `KeepBest` |

## Results

Cart-pole, 80,000 steps, greedy mean return over 20 or 100 episodes, with the default setting unless noted. Each setting was judged on seeds it had not been tuned on.

### Why runs fail

The curves of failing seeds show the pattern. Seed 6 reaches 500 at 40,000 to 60,000 steps and falls to 55 at 80,000. Seeds 23 and 24 fall back after 30,000 steps. Most failing seeds learn the task first and then forget it. The replay sampling and the target update were checked against the code and are correct.

### Single-knob changes do not help

Tuning seeds 1 to 8, then fresh seeds 21 to 44 and 45 to 60 for the two that looked best:

| Change | Seeds 1–8 | Other seeds |
| --- | --- | --- |
| none (Double, soft target τ 0.01, squared error) | 6 of 8, mean 413 | 21–44: 13 of 24, mean 345 |
| soft target τ 0.02 | 8 of 8, mean 500 | 21–44: 12 of 24, mean 362 |
| exploration over 5,000 steps | 5 of 8, mean 339 | |
| exploration over 30,000 steps | 3 of 8, mean 310 | |
| replay buffer 200,000 | 3 of 8, mean 283 | |
| learning rate 3e-4 | 5 of 8, mean 382 | |
| batch 128 | 5 of 8, mean 372 | |
| discount 0.95 | 0 of 8, mean 186 | |
| learning rate decays linearly to 1e-4 | | 45–60: 8 of 16, mean 327 (baseline 7 of 16, mean 315) |

The τ 0.02 result on seeds 1 to 8 was the best of eight and did not hold on fresh seeds: that is the selection effect, not an improvement. None of the changes is kept.

### Keeping the best checkpoint

`KeepBest` scores the greedy policy every `CheckEvery` steps on `CheckEpisodes` episodes of a separate environment, and returns the network with the best score. The checks use their own seed, so the test seed (1001) is not used for selection.

Seeds 61 to 84, never used before (24 runs, greedy mean over 20 episodes):

| Setting | Solved (500) | Mean |
| --- | --- | --- |
| default | 16 of 24 | 380 |
| `KeepBest` | 24 of 24 | 500 |

`KeepBest` costs one greedy evaluation of 10 episodes every 5,000 steps: about 16 checks per 80,000-step run, far cheaper than the training itself. It does not make learning more stable; it stops the network from being judged after it has forgotten. It also depends on the check episodes being representative: with 10 episodes the check is noisy, and a policy that is good on the check episodes but not in general would still be selected.

Under method 2 ([gates](gates.md)), on the confirmation seeds 101 to 110 with 80,000 steps, double DQN with τ 0.01 meets its gate of 200 only at the margin (IQM 381, exactly seven of ten seeds; 101, 103 and 107 stay between 95 and 136), and `KeepBest` reaches 500 on every seed. Use `KeepBest` when the result must be reliable.

More training does not cure the forgetting (v0.41, development seeds 41 to 48, same setting): 6 of 8 seeds reached 200 at 80,000 steps (IQM 442), 7 of 8 at 160,000 (IQM 500) and 4 of 8 at 320,000 (IQM 232). A longer run gives the network more chances to forget, so the gate was not given more budget; `KeepBest` is the remedy.

The quality test checks seed 1 with the default setting and the threshold 200. The regression test `TestKeepBestAvoidsCollapse` checks seeds 61 and 62 with `KeepBest` and the threshold 200; it is skipped in short mode.

## Prioritized replay

`Prioritized: true` samples the replay buffer in proportion to the size of the TD errors, raised to `PriorityAlpha` (default 0.6). A transition is drawn with probability p_i^α / Σ p_j^α, where p_i = |δ_i| + 10⁻⁶. The sampling is stratified: a batch is drawn from equal parts of the total priority. Because replayed transitions are no longer a uniform sample, each loss is weighted by an importance weight (N·P(i))^(−β), normalized so that the largest weight in a batch is one. β starts at `PriorityBeta` (default 0.4) and rises linearly to 1 over `TotalSteps`. A new transition gets the largest priority seen, so it is replayed at least once.

The sum tree (`internal/sumtree`) keeps the priorities, so a draw and an update both take O(log n) time. The default is uniform sampling, which keeps the old results unchanged; `Prioritized` is off.

Cart-pole, 80,000 steps, Double, τ 0.01, eight seeds (1 to 8), 50 evaluation episodes, solved means 200 or more:

| Replay | Solved | Mean return over the eight seeds |
| --- | --- | --- |
| uniform | 7 of 8 | 412 |
| prioritized | 8 of 8 | 439 |

With eight seeds the difference is not significant. Prioritized replay is in the library because it is the standard improvement and the sum tree is what it needs; it is not switched on by default. The tests check the sampling frequencies against the priorities, the weights and the rejection of bad transitions.

## Variants

Four switches build on the standard learner. Each is off by default, so the default results do not change.

- **`NSteps`:** the target uses the discounted sum of `NSteps` rewards and the value `NSteps` steps later. A terminal step ends every window; the incomplete windows of a truncated episode are not stored.
- **`Dueling`:** the head outputs a state value and an advantage per action, combined as V + A − mean A. The network is one trunk and one head; the result is folded back into one network with one output per action.
- **`Quantiles`:** QR-DQN. The head outputs `Quantiles` values per action, trained with the quantile Huber loss; the policy acts on their mean.
- **`Noisy`:** noisy linear head with factorised Gaussian noise (`NoisySigma`, default 0.5), resampled for each action and each update. It replaces the ε-greedy exploration.
- **`Atoms`:** the categorical return distribution (C51, see below). The head outputs `Atoms` logits per action on a fixed support from `VMin` to `VMax`.

`Result.Q` is a network with one output per action: the dueling, quantile and noisy variants are folded into it after training, so `Greedy`, the export and the saved networks work as before. Dueling, quantile, noisy and categorical variants need at least one hidden layer.

### Categorical distribution (C51)

With `Atoms` set (at least 2), the learner keeps a probability distribution over the return of every action, on `Atoms` points evenly spaced from `VMin` to `VMax`. The head gives one logit per action and point; a softmax per action gives the probabilities, and the value of an action is the expectation over the support. The target of a step is the distribution of `r + γⁿ·z` for the next state's best action, projected back onto the support: a value between two points splits its mass between them, and a value outside the support is clipped to its end. The loss is the cross-entropy between the projected target and the distribution of the action taken; with prioritized replay, the priority of a transition is that cross-entropy minus the target's entropy (the Kullback-Leibler divergence).

The expectation is not a linear function of the outputs, so this network cannot be folded into one with an output per action. A run returns `Result.Categorical` instead of `Result.Q`:

| Piece | What it does |
| --- | --- |
| `Categorical.Net`, `Categorical.Support` | the network with `actions × atoms` logits, action by action, and the support |
| `Categorical.Predict(obs)` | the expected return of every action |
| `Categorical.Distribution(obs)` | the probabilities of every action's atoms |
| `Categorical.Write`, `dqn.ReadCategorical` | save and load, format version 1 |
| `dqn.Values` | the interface of `Predict`, which `*nn.Network` and `*Categorical` both satisfy; `Greedy` and `MaskedGreedy` take it |

`Result.Policy()` works for both. The checkpoint stores the support and refuses a configuration with another one. `Atoms` cannot be combined with `Quantiles` or with action branching. Choose `VMin` and `VMax` to bound the discounted returns of the task: a return outside them is clipped, and the values near the clipped end lose their resolution.

Cart-pole, seed 1, 40,000 steps, Double DQN with a soft target (τ 0.01), greedy return over 50 episodes:

| Variant | Greedy return |
| --- | --- |
| n-step (3) | 499.3 |
| dueling | 424.6 |
| noisy networks | 500.0 |
| quantiles (16) | 174.4 |

These are single seeds with a fixed budget; the quantile variant is the slowest of the four here and probably needs more steps. The test `TestVariantsLearnCartPole` asserts at least 100 for each.

## Rainbow

`dqn.Rainbow()` returns one configuration with every improvement of this package switched on: double estimates, dueling networks, three-step returns, noisy layers (σ 0.5), prioritized replay (α 0.6, β 0.4) and 51 quantiles, on hidden layers of 64 and 64, a soft target update (τ 0.01) and a learning rate of 1e-3. The quantiles stand in for the categorical distribution of the original Rainbow agent; `dqn.RainbowCategorical` has that distribution (see below). Set `TotalSteps` and `Seed` on the result:

```go
cfg := dqn.Rainbow()
cfg.TotalSteps, cfg.Seed = 80_000, 1
res, err := dqn.Train(ctx, cartPole, cfg)
```

**Gate, version 2** (`TestRainbowGate`, method 2 of [gates](gates.md)): cart-pole, 80,000 steps, greedy return over 100 episodes, seeds 101 to 110. Declared: IQM at least 400, and 70 % of the seeds at least 400. Result: **met at the margin**, IQM 457 [345, 498]; the seeds score 500, 500, 163, 270, 500, 444, 490, 500, 488 and 321, so exactly seven of ten reach 400, and the interval reaches below the threshold. More budget does not help (v0.41, development seeds 41 to 48): 6 of 8 seeds reached 400 at 80,000 steps (IQM 494) and 5 of 8 at 160,000 (IQM 418); like plain DQN, the preset forgets with longer training. The gate stays as it is; the categorical preset `dqn.RainbowCategorical` meets its gate on every seed.

**Comparison** (`TestRainbowComparisonGate`): each single improvement on the same network, target update and learning rate, the same seeds and budget. Declared: the preset's IQM is at least 0.9 times the best single variant's. Result: **met**.

| Configuration | IQM | 95 % interval |
| --- | ---: | --- |
| prioritized replay | 493.9 | 409.3 to 500.0 |
| **Rainbow preset** | **457.1** | 345.1 to 498.3 |
| three-step returns | 394.4 | 277.1 to 490.9 |
| double | 381.0 | 202.6 to 500.0 |
| plain DQN | 349.7 | 181.8 to 497.2 |
| dueling | 347.1 | 158.9 to 500.0 |
| noisy layers | 310.1 | 150.2 to 469.8 |
| 51 quantiles | 198.3 | 80.5 to 293.3 |

On cart-pole the combination is better than every single improvement except prioritized replay, which alone is as good or better: the probability that a run of the preset beats a run of prioritized replay is 0.37. Quantiles alone learn slowly at this budget, as in the variants above. The preset is a sound default for a new problem; for cart-pole, prioritized replay alone is enough.

**Categorical preset.** `dqn.RainbowCategorical(vmin, vmax)` is the preset with 51 atoms from `vmin` to `vmax` in place of the quantiles, as in the original agent; everything else is the same. Its result is `Result.Categorical`.

```go
cfg := dqn.RainbowCategorical(0, 100) // cart-pole: returns of up to 1/(1−0.99) = 100
cfg.TotalSteps, cfg.Seed = 80_000, 1
```

**Gate** (`TestRainbowCategoricalGate`, v0.40, method 2, declared before the run): `RainbowCategorical(0, 100)`, cart-pole, 80,000 steps, greedy return over 100 episodes, seeds 101 to 110. Declared: IQM at least 400, and 70 % of the seeds at least 400. Result: **met**, IQM 500 [496, 500]; every seed reaches 500 except 103 (478). The probability that it beats the quantile preset on the same seeds is 0.76; that comparison was logged for information and is not part of the gate.

Development, seeds 4 to 8 (not the gate's): the categorical preset scored 500.0, 494.0, 475.6, 500.0 and 466.3. The categorical distribution alone (one-step targets, no other improvement, VMin 0, VMax 100) scored 9.4, 62.3, 20.7, 10.0 and 82.2, and on seeds 4 to 6 double estimates (9.4, 99.7, 9.4), a learning rate of 2.5e-4 (139.0, 231.5, 11.4) and a wider support with a hard target (135.3, 18.0, 24.8) did not change that; 51 quantiles alone scored 134.5, 149.5 and 51.0 there. As with the quantiles, the distribution alone learns slowly at this budget, and the combination is what learns. A test on a two-step chain (`TestCategoricalLearnsATwoStepChain`) checks that the learned distribution is the exact one.

Version 1 asked for 400 on each of the seeds 1 to 3 and was not met (449.5, 500.0, 143.0); it also named a comparison on the grid goal, which cannot be run as written: the preset uses three-step returns, and the relabelling hook that makes the grid learnable needs one-step returns.

## Hindsight replay

`Config.Relabel` takes the same function as the continuous learners (see [her](her.md)): it is called at the end of every episode with the episode's steps and stores the transitions it returns as one-step transitions. It needs `NSteps` 1, because a relabelled copy has no n-step sequence behind it, and it needs a discrete action space; `her.Hook` works with `envs.NewGridGoal`. On a 10 × 10 grid with 5,000 steps, the hook takes the success rate from about 0.09 to about 0.66 (seeds 51 to 53 give 0.73 to 0.81 with it and 0.04 to 0.16 without it); the test is `TestHERSolvesTheGridGoalWithDQNAndTheHook`.

## Not yet

- Stability without checkpoint selection: the learning itself still collapses on about a third of seeds. `KeepBest` hides that from the final result; it does not remove it.
- Results on other environments: all numbers here are cart-pole.
- The quantile Rainbow is robust only at the margin of its gate: three of ten seeds stay below 400 (see [Rainbow](#rainbow)). The categorical preset met its gate on every seed; it has been measured on cart-pole only.
- The hindsight hook takes one-step returns only; with `NSteps` above 1 it is refused (see above).

See [the roadmap](../ROADMAP.md#v040--value-based-learning-dqn-with-a-replay-buffer) and [the changelog](../CHANGELOG.md).
