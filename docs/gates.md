# Gates: how a learning result is judged

A gate is a test that trains a learner and compares its result with a threshold. It is the repository's evidence that an algorithm does what its guide says. This page describes how gates are built and judged, and lists every gate with its result, including the ones that were not met.

![Gates](img/gates.svg)

Gates are skipped under `go test -short`. Run one with `go test -run <name> -timeout 3h ./<package>`; the test names are in the table at the end.

## Why the method changed

The first gates asked for a threshold on each of three seeds. That is fragile in two directions. One unlucky seed fails a learner that works: the Rainbow preset reached 449.5 and 500.0 on two seeds and 143.0 on the third, and 420.5, 500.0 and 495.7 on three other seeds. And three good seeds can pass a learner that works only sometimes. Deep reinforcement learning varies a lot from seed to seed, so a gate has to look at the spread, not at single runs.

Several gates also did not measure what they were meant to:

- a constraint gate whose limit the unconstrained policy already kept (the multiplier stayed at zero);
- a constraint gate on a task the learner does not solve at all, so that a low cost said nothing;
- a return clause that compared two single runs against a ±20 % band.

## The method (version 2)

1. **Two kinds of seeds.** Development seeds (1 to 99) may be looked at as often as needed, and settings may be chosen on them. Confirmation seeds (101 to 110, `gate.ConfirmSeeds`) are used once, for the gate. A gate's next version runs on new seeds (111 to 120, `gate.NextSeeds`), never on seeds whose results are known.
2. **Thresholds first.** The threshold, the seeds, the budget and the score are written in the test file before the confirmation run. A gate is never changed to fit its result; a better gate is a new version, declared before its own run, and the old result stays in the table below.
3. **The score per seed.** Each gate names one number per seed. The default is the final policy, acting greedily, over 50 or 100 evaluation episodes with a fixed evaluation seed: that is the policy a user deploys. A gate may score the last fifth of the training episodes instead when the claim is about training, as the SAC constraint gate does for the cost the learner keeps while it learns. The test file says which.
4. **The pass rule.** A gate passes when
   - the interquartile mean (IQM) of the scores over the ten seeds meets the threshold, and
   - at least 70 % of the seeds meet the threshold on their own.

   The IQM is the mean of the middle half of the scores: one very bad or one very lucky seed does not move it. The share keeps a gate from passing on a few good seeds.
5. **The report.** Every gate logs the IQM with its 95 % stratified bootstrap interval, the share, and the score of every seed. The helper is `internal/gate`; the statistics are those of package [`stats`](stats.md).

### Constrained gates

A constraint gate is only informative when the constraint binds and the task is learned. It has three clauses, each judged with the pass rule:

1. **The limit binds:** the cost of the unconstrained policy on the same seeds is at least the limit. The limit is chosen on development seeds.
2. **Cost:** the cost of the constrained policy is at most the limit.
3. **Return:** the return is normalized per seed, 0 at a trivial policy (the zero action, or always the same action) and 1 at the IQM of the unconstrained runs. The IQM of the normalized return must be at least the declared threshold, 0.8 so far. A binding constraint may cost some return; the clause asks that the policy keeps most of what it learned.

Costs and returns of both runs are read the same way, by `gate.Record`, a wrapper that sums them per episode without changing the run. The learners record costs only when a constraint is set, so an unconstrained cost read from them would be zero.

### Comparisons

- **"A is better than B"** uses the probability of improvement from `stats` with its bootstrap interval, and passes when the lower end of the interval is above 0.5.
- **"A is not worse than the best of several"** compares IQMs: A's IQM must be at least a declared share (0.9 so far) of the largest IQM of the others. The probability of improvement is logged for information.

## Why the constrained gates changed

The constrained gates were redesigned after their first versions; the reasons are measurements, not results that were disliked.

- **PPO and the pendulum.** Version 1 of the PPO gate used the pendulum with a cost for speeds above 4 rad/s. PPO does not learn the unscaled pendulum: about −1150 after a million steps, close to random play (about −1200). Its cost was low because it never swung up, so the gate measured nothing about the constraint. Version 2 uses cart-pole, which PPO solves, with a cost for the distance of the cart from the centre.
- **SAC and the speed cost.** SAC solves the pendulum, but a swing-up needs about 7.7 rad/s at the bottom, so every successful episode spends about nine steps above 4 rad/s. A limit above that does not bind (version 1: λ stayed at zero); a limit below it cannot be kept without giving up the task (the binding version: costs of 7.8 to 9.0 against a limit of 4, λ at 22 to 24; development seeds: 7.7 to 9.5 for limits of 5 to 9). Version 2 uses a cost for the torque, which the policy can lower a little at a time.
- **Scores.** PPO version 2 scored the last fifth of the training episodes. Its cost clauses were met; its return clause was not, because the stochastic policy drops the pole more often while it is pushed towards the centre. Version 3 scores the final greedy policy, on new seeds; it is met. Both results are below.

The details, with every seed, are in [constraints](constraints.md#gates).

## Gates and results

Every result below is from the confirmation seeds 101 to 110 unless the row says otherwise. The intervals are 95 % stratified bootstrap intervals of the IQM, or of the probability of improvement for comparisons. A gate is **met** when both its IQM and its share of 70 % are met (or, for a comparison, when the lower end is above 0.5).

### Main learners, method 2 (declared 2026-12-26)

| Gate | Test | Threshold | Result |
| --- | --- | --- | --- |
| PPO on cart-pole | `pg` `TestPPOGate` | greedy return IQM ≥ 475 | **met**: IQM 500, every seed 500 |
| A2C on cart-pole | `pg` `TestA2CGate` | greedy return IQM ≥ 200 | **met**: IQM 439 [376, 486], every seed (288 to 500) |
| TRPO on cart-pole | `pg` `TestTRPOCartPoleGate` | greedy return IQM ≥ 475 | **met**: IQM 500, every seed |
| TRPO on the scaled pendulum | `pg` `TestTRPOPendulumGate` | mean-action return IQM ≥ −200 | **met**: IQM −158 [−167, −155], every seed (−176 to −150) |
| Observation offset | `pg` `TestObservationOffsetGate` | without normalization IQM ≤ 490; with it, return ratio IQM ≥ 0.9 | **met**: 41.5 [29.9, 52.2] without; ratio 1.00 with, every seed |
| DQN on cart-pole | `dqn` `TestDQNGate` | greedy return IQM ≥ 200 | **met at the margin**: IQM 381 [203, 500], exactly 70 % (101 = 117, 103 = 95, 107 = 136 miss) |
| DQN with `KeepBest` | `dqn` `TestDQNKeepBestGate` | greedy return IQM ≥ 475 | **met**: IQM 500, every seed |
| Branching DQN on the dials | `dqn` `TestBranchingGate` | last fifth IQM ≥ 8.5 | **met**: IQM 9.67 [9.65, 9.70], every seed |
| TD3 on the pendulum | `td3` `TestTD3Gate` | deterministic return IQM ≥ −200 | **met**: IQM −162 [−232, −161], 90 % (107 = −568 misses) |
| DDPG on the pendulum | `td3` `TestDDPGGate` | deterministic return IQM ≥ −200 | **met**: IQM −157 [−160, −156], every seed |
| SAC on the pendulum | `sac` `TestSACGate` | deterministic return IQM ≥ −200 | **met**: IQM −157 [−157, −156], every seed |
| CrossQ (β₁ 0.5, 256 units) faster than SAC | `sac` `TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum` | probability of fewer steps to −200, lower end > 0.5 | **not met**: 0.74 [0.48, 0.95]; medians 4,600 against 5,200 steps |
| HER: offline TD3, point goal | `her` `TestHERSolvesThePointGoalOnlyWithRelabelling` | success with HER IQM ≥ 0.9; without ≤ 0.495 | **met**: 1.00 with, 0.003 without, every seed |
| HER: online TD3 with the hook | `her` `TestHERSolvesThePointGoalOnlineWithTheHook` | as above | **met**: 1.00 [0.998, 1] with, 0.001 without, every seed |
| HER: online SAC with the hook | `her` `TestHERSolvesThePointGoalOnlineWithSAC` | as above | **met**: 1.00 with, 0.016 without, every seed |
| HER: DQN with the hook, grid goal | `her` `TestHERSolvesTheGridGoalWithDQNAndTheHook` | with HER IQM ≥ 0.5; without ≤ 0.295 | **met**: 0.652 [0.59, 0.695] with (90 %; 102 = 0.43), 0.053 without |
| ARS on cart-pole, linear policy | `ars` `TestARSSolvesCartPole` | return IQM ≥ 475 | **not met** (version 2): IQM 418 [173, 500], 70 % (107, 108, 110 stay at 9 to 10); a bug, see version 3 below |
| ARS on the pendulum | `ars` `TestARSSolvesPendulum` | return IQM ≥ −200 | **met**: IQM −153 [−153, −153], every seed |
| GAIL on the pendulum (removed in v0.39) | `gail` `TestGAILMatchesTheExpertOnPendulum` | return minus the expert's IQM ≥ −50 | **not met** (version 2): IQM −66.4 [−297, −27.5], 70 % (102 = −706, 106 = −190, 109 = −497); a bug, see version 3 below |

### Versions v0.28 to v0.37, method 2 (declared before their runs)

| Gate | Test | Threshold | Result |
| --- | --- | --- | --- |
| MARWIL over cloning on random cart-pole play | `offline` `TestMARWILGate` | return ratio IQM ≥ 2 | **met**: IQM 6.83 [5.23, 12.5], every seed |
| REDQ (five updates a step) faster than SAC | `sac` `TestREDQGate` | probability of fewer steps to −200, lower end > 0.5 | **met**: 1.00 [1.00, 1.00]; medians 3,100 against 5,200 steps, faster on every seed |
| Asynchronous learner, four actors | `async` `TestAsyncGate` | greedy return IQM ≥ 475 | **not met**: IQM 467 [368, 500], 60 % (105 = 224, 106 = 343, 107 = 299, 110 = 463 miss); one actor: 500 on every seed, reported; the wrong scenario, see version 2 below |
| TPE on the toy objective | `tune` `TestToyGate` | share of the optimum IQM ≥ 0.95 | **met**: IQM 0.995 [0.989, 0.999], every seed; random search 0.63 to 0.98 |
| Tuned SAC against the default, 4,000 steps | `tune` `TestTunedSACGate` | probability of a higher return, lower end > 0.5 | **met**: 1.00 [1.00, 1.00]; medians −156.7 against −263.4 |
| Shared LinUCB against separate models | `bandit` `TestSharedFeaturesGate` | rounds to 99 % of the best price, ratio IQM ≤ 0.99 | **met**: IQM 0.283 [0.195, 0.552], 90 % (109 misses) |
| Neural-linear bandit on a non-linear reward | `bandit` `TestNeuralFeaturesGate` | reward over the oracle's IQM ≥ 0.9 | **met**: IQM 0.998, every seed; the linear model reaches 0.61 to 0.64 |
| Interval bandit against a fixed grid | `bandit` `TestIntervalGate` | regret ratio IQM ≤ 0.99 | **met**: IQM 0.070 [0.058, 0.088], every seed |
| Recurrent DQN on the delayed cue, delay 30 | `recurrent` `TestRecurrentDQNGate` | accuracy IQM ≥ 1; feed-forward DQN ≤ 0.6 | **met**: IQM 1 [0.916, 1], 90 % (103 = 0.50 misses); feed-forward IQM 0.476 |
| RND on the 20 × 20 sparse grid | `rnd` `TestRNDGate` | goal reached IQM ≥ 0.5; the bonus helps, lower end > 0.5 | **not met**: first clause met (8 of 10 seeds, without the bonus 4 of 10); probability 0.70 [0.50, 0.90]; a design flaw and a clause ten seeds cannot show, see version 2 below |
| gSDE with PPO on the scaled pendulum | `pg` `TestGSDEGate` | return IQM ≥ −200 | **met**: IQM −173 [−263, −166], 90 % (104 = −678 misses); probability that it beats the default Gaussian 0.12 [0.00, 0.32], reported |

### New versions after the diagnosis (seeds 111 to 120, declared 2026-12-27)

Five gates of method 2 were not met. Each was examined on development seeds
before anything was changed, to tell a gate that asks too much from a learner
that computes something wrong:

| Gate | Finding | Kind |
| --- | --- | --- |
| ARS on cart-pole | A linear policy started from random weights. On three seeds one action was preferred by far more than a perturbation of ±0.03 changes, every candidate played the same and the update was zero for good. The paper starts at zero; on the development seeds 21 to 40 that took the solved seeds from 10 to 20. | bug, fixed |
| GAIL on the pendulum | The discriminator built a new Adam optimizer at every step. Adam keeps its moments in the optimizer, so every step was its first: a step of the learning rate times the sign of the gradient. With one optimizer for the run the seeds within 50 of the expert went from 8 to 10 of 12 (development seeds 11 to 16, 21 to 26). The setting of the gate is now the default. | bug, fixed |
| RND on the sparse grid | The bonus is positive at every step, so an episode that ends at the goal loses the bonuses it would still collect: every run found the goal during training (20 of 20, without the bonus 9 of 20), but the greedy policy went there on only 12. `Config.DecaySteps` lets the bonus fall to zero; with it 16 of 20. The second clause compared scores of 0 and 1 on ten seeds, which cannot show even 8 of 10 against 4 of 10. | design flaw, fixed; clause too weak to decide |
| Asynchronous learner | No error in V-trace, the advantages or the entropy gradient (checked against the paper). On plain cart-pole a step costs almost nothing and the single learner is the bottleneck, so four actors cannot be faster; the gate also asked 475 where the A2C gate asks 200. With a step of 200 µs the throughput scales (2,800 steps a second with one actor, 23,800 with eight). | wrong scenario, too strict |
| CrossQ faster than SAC | The comparison is right; the effect is small. Paired on the seeds 101 to 110, CrossQ needed 500 fewer steps on average (sd 829, t ≈ −1.9), about 10 %, which ten seeds cannot show. The paper normalizes with batch norm, which gopher-learn lacked; `sac` used layer norm. Version 3 with batch normalization (v0.41, seeds 111 to 120) is met: faster on every seed, 0.99 [0.97, 1.00]. | correct, small effect with layer norm; met with batch norm |

| Gate | Test | Version | Threshold | Result |
| --- | --- | --- | --- | --- |
| ARS on cart-pole, linear policy | `ars` `TestARSSolvesCartPole` | 3 | return IQM ≥ 475 (as version 2) | **met**: IQM 500, every seed 500 |
| GAIL on the pendulum (removed in v0.39) | `gail` `TestGAILMatchesTheExpertOnPendulum` | 3 | return minus the expert's IQM ≥ −50 (as version 2) | **met, at the margin**: IQM −33 [−103, −14.6], exactly 70 % (112 = −327, 116 = −58.9, 119 = −124 miss) |
| RND on the 20 × 20 sparse grid | `rnd` `TestRNDGate` | 2 | goal reached IQM ≥ 0.5; the bonus finds the goal sooner, lower end > 0.5 | **met, at the margin**: 7 of 10 seeds reach the goal (without the bonus 5); probability of finding it sooner 0.80 [0.52, 1.00], with the bonus found on every seed, without on six |
| Asynchronous learner | `async` `TestAsyncGate` | 2 | with 200 µs steps four actors ≥ 3 × the steps a second of one; greedy return IQM of four ≥ 0.9 × that of one | **met**: ratio IQM 4.05, every seed (16,250 against 4,015 steps a second); returns IQM 500 against 500, probability that four do better 0.55 [0.40, 0.70], reported |

### The two method-1 gates under method 2 (seeds 101 to 110, declared 2026-12-27)

| Gate | Test | Version | Threshold | Result |
| --- | --- | --- | --- | --- |
| Sequential estimators on the chain | `ope` `TestSequentialEstimatorsOnTheChainGate` | 2 | per seed the mean of 50 logs of 100 episodes; distance from the true value (0.619) at most 0.05 for PDIS, self-normalized IS and sequential DR, at most 5 % for the FQE direct estimate; PDIS within 3 standard errors | **met**; PDIS at the margin: distance IQM 0.032 [0.012, 0.058], exactly 70 % (103, 109, 110 miss); self-normalized IS 0.004, sequential DR 0.003, FQE 0.001, every seed; PDIS in standard errors IQM 1.0, 90 % |
| Observation normalization, unequal scales | `pg` `TestObservationNormalizationGate` | 2 | cart-pole with the cart's position and velocity times 1000 and the pole's angle and angular velocity times 0.001; without normalization return IQM ≤ 490; with it (frozen) at least 0.9 of the unscaled run | **met**: without normalization IQM 40.8 [39.7, 41.8], every seed; with it 1.00 of the unscaled run, every seed |

Version 1 of the normalization gate scaled every input by 1000; PPO solved that without normalization, so its premise was wrong. Version 2 was explored on the development seeds 21 to 24 (about 40 without normalization, 500 with it) and declared before its run. PDIS is the estimator with the largest variance: on single sets of 50 logs it misses 0.05 on three seeds of ten, its self-normalized and doubly robust versions do not.

### The main learners on linux/amd64 (2026-12-27)

The same gates, unchanged, on a GitHub-hosted runner (Ubuntu, linux/amd64), started by hand with the workflow `Gates`. Runs repeat bit for bit on one platform, not across platforms (fused multiply-add changes the last bits), so the seeds land differently; the claims hold on both.

| Gate | darwin/arm64 | linux/amd64 |
| --- | --- | --- |
| PPO on cart-pole | met, IQM 500, every seed | **met**, IQM 500, every seed |
| A2C on cart-pole | met, IQM 439, every seed | **met**, IQM 432 [340, 490], 90 % (109 = 165 misses) |
| TRPO on cart-pole | met, IQM 500 | **met**, IQM 500, every seed |
| TRPO on the scaled pendulum | met, IQM −158 | **met**, IQM −156 [−162, −155], every seed |
| DQN on cart-pole | met at the margin, IQM 381, 70 % | **met**, IQM 336 [203, 461], 80 % (101 = 109, 109 = 115 miss) |
| SAC on the pendulum | met, IQM −157, every seed | **met**, IQM −157 [−158, −156], every seed |
| TD3 on the pendulum | met, IQM −162, 90 % (107 misses) | **met**, IQM −163 [−206, −161], 90 % (104 = −409 misses) |
| DDPG on the pendulum | met, IQM −157, every seed | **met**, IQM −158 [−159, −157], every seed |

### Gates of v0.25 to v0.27, method 2

These ran when they were declared and were run once more on 2026-12-27, after v0.28 to v0.37 had changed `pg`, `sac` and `dqn`. Every rerun gave the same scores, seed for seed: the new options are off by default and leave the random draws of the old configurations unchanged.

| Gate | Test | Version | Seeds | Threshold | Result |
| --- | --- | --- | --- | --- | --- |
| Rainbow on cart-pole | `dqn` `TestRainbowGate` | 2 | 101–110 | greedy return IQM ≥ 400 | **met**, at the margin: IQM 457 [345, 498], exactly 70 % of seeds (163 and 270 and 321 miss) |
| Rainbow against its single improvements | `dqn` `TestRainbowComparisonGate` | 2 | 101–110 | IQM ≥ 0.9 × best single variant | **met**: 457.1 against 0.9 × 493.9 (prioritized replay alone); probability that the preset beats it 0.37 |
| Constrained PPO, cart-pole centre cost | `pg` `TestConstraintGate` | 3 | 111–120 | binds, cost ≤ 10, normalized return ≥ 0.8 (final policy) | **met**: cost IQM 4.09, return IQM 1.00, all seeds |
| Constrained PPO, cart-pole centre cost | — | 2 | 101–110 | as version 3, on training episodes | not met: cost met (IQM 8.96, 80 %), return IQM 0.78 (40 %) |
| Constrained SAC, pendulum torque cost | `sac` `TestConstraintGate` | 2 | 101–110 | binds, cost ≤ 40, normalized return ≥ 0.8 | **met**: unconstrained cost IQM 77.4, constrained 39.2 (80 %), return IQM 1.00 |
| PPO on multi-discrete actions (dials) | `pg` `TestMultiDiscreteGate` | 1 | 101–110 | greedy return IQM ≥ 9 of 10 | **met**: IQM 10, all seeds |

### Gates of v0.40, method 2

| Gate | Test | Version | Seeds | Threshold | Result |
| --- | --- | --- | --- | --- | --- |
| Categorical Rainbow (C51) on cart-pole | `dqn` `TestRainbowCategoricalGate` | 1 | 101–110 | greedy return IQM ≥ 400, 70 % of seeds | **met**: IQM 500 [496, 500], every seed (103 = 478, the others 500); probability 0.76 of beating the quantile preset, logged only |
| Tuned grid-goal configuration (DQN with the hindsight hook) | `tune` `TestTunedGridGate` | 1 | 101–110 | tuned success IQM ≥ 0.9, 70 % of seeds; probability of improvement over the default, lower end > 0.5 | **met**: IQM 0.993 [0.987, 0.997], every seed (0.975 to 1.000); the default 0.430 to 0.740; probability 1.00 [1.00, 1.00] |
| Tuned cart-pole configuration (DQN, 20,000 steps) | `tune` `TestTunedCartPoleGate` | 1 | 101–110 | probability of improvement over the default, lower end > 0.5 | **met**: 0.90 [0.70, 1.00]; tuned IQM 466 [350, 500], seven seeds at 499 or 500, 107 = 62.9; default IQM 142 [132, 161] |

### Gates of v0.41, method 2

| Gate | Test | Version | Seeds | Threshold | Result |
| --- | --- | --- | --- | --- | --- |
| CrossQ with batch normalization faster than SAC | `sac` `TestCrossQWithBatchNormIsFasterThanSACOnThePendulum` | 3 | 111–120 | probability of fewer steps to −200, lower end > 0.5 | **met**: 0.99 [0.97, 1.00]; faster on every seed; medians 3,500 against 5,700 steps (version 2, with layer normalization, not met) |
| TRPO on the unscaled pendulum | `pg` `TestTRPOUnscaledPendulumGate` | 2 | 111–120 | mean-action return IQM ≥ −200, 70 % of seeds; normalized values, 400,000 steps | **met**: IQM −154 [−156, −152], every seed (−150 to −158); version 1 (method 1, 200,000 steps, seeds 71 to 75) missed −200 on three of five |
| NeuralUCB on the bump task | `bandit` `TestNeuralUCBGate` | 1 | 101–110 | reward over the oracle's over the last 500 of 3,000 rounds, IQM ≥ 0.9, 70 % of seeds | **met**: IQM 0.997 [0.997, 0.998], every seed (0.996 to 0.998); over all rounds, reported: NeuralUCB 0.80 to 0.95, the neural-linear model 0.96 to 0.97 |

### Method 1, kept for the record

A threshold on each of a few seeds. The learner gates among them were replaced by the method-2 gates above; their old results stay here:

| Gate | Test | Seeds | Result |
| --- | --- | --- | --- |
| Rainbow on cart-pole, version 1 | — | 1–3 | not met: 449.5, 500.0, 143.0 (400 on every seed) |
| Constrained PPO, pendulum speed cost, version 1 | — | 1–3 | cost met, return not met; the task is not learned (see above) |
| Constrained SAC, pendulum speed cost, version 1 | — | 1–3 | met, but the limit did not bind |
| Constrained SAC, speed cost, binding limit 4 | — | 7–9 | not met: 7.8, 8.9, 9.0 |
| Branching DQN on the dials | `dqn` `TestBranchingGate` | 1–3 | met: 9.65, 9.71, 9.62 (8.5 required) |
| Sequential off-policy estimators on a chain | `ope` `TestSequentialEstimatorsOnTheChainGate` | 50 logs | met; version 2 under method 2 met (above) |
| Observation normalization, scaled inputs | `pg` `TestObservationNormalizationGate` | 1–3 | first clause not met (PPO solves the scaled task without normalization; the premise was wrong), second clause met; version 2 with unequal scales met under method 2 (above) |
| Observation normalization, shifted inputs | `pg` `TestObservationOffsetGate` | 1–3 | met |
| ARS on cart-pole and the pendulum | `ars` `TestARSSolvesCartPole`, `TestARSSolvesPendulum` | 1–3; 61–65 | met (the pendulum after four failed seed sets, recorded in [ARS](ars.md)) |
| TRPO on cart-pole and the scaled pendulum | `pg` `TestTRPOSolvesCartPole`, `TestTRPOSolvesPendulum` | 1–3 | met; on the unscaled pendulum three of five fresh seeds miss −200 |
| GAIL on the pendulum (removed in v0.39) | `gail` `TestGAILMatchesTheExpertOnPendulum` | 1–3 | met; tuning seed 15 fails under every setting tried |
| CrossQ against SAC on the pendulum | `sac` `TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum` | 81–86 | met for β₁ 0.5 and 256 units; on the mountain car equal, not faster |
| HER: TD3 online, SAC online, DQN on the grid, offline | `her` gate tests | 41–43; 51–53; 1–3 | met |

Older quality tests (`TestPPOSolvesCartPole`, `TestSACSwingsUpPendulum`, `TestTD3SwingsUpPendulum` and others, skipped under `-short`) check that a learner solves its task on one or a few seeds; they are smoke tests of learning, not gates in the sense of this page.

## Open

- CrossQ faster than SAC: version 2, with layer normalization, not met (0.74 [0.48, 0.95]); the effect was small (about 10 %), and it was not rerun with more seeds, which would have been a new gate chosen after seeing the result. Version 3, with batch normalization as in the paper and declared before its run on the seeds 111 to 120, is met (0.99 [0.97, 1.00], every seed). ARS, GAIL, RND and the asynchronous learner were not met in their earlier versions and met in new versions on the seeds 111 to 120, after the fixes above; GAIL and RND at the margin. GAIL was removed in v0.39 (without a gradient penalty on the discriminator, which needs second derivatives that gopher-learn will not provide, the imitator stayed unstable across seeds: version 3 of its gate met only at the margin, with three of ten seeds far from the expert); its rows stay here as the record. [open items](open-items.md#2-decisions-on-gates-that-are-not-met-or-met-only-at-the-margin)
- Every gate is under method 2: the sequential estimators of `ope` and the normalization gate ran their version 2 on 2026-12-27, both met (PDIS at the margin).
- The gates of the main learners ran on darwin/arm64 and on linux/amd64 (all met on both). The other gates ran on darwin/arm64 only. The workflow `Gates` runs one by hand on GitHub; there is no schedule.
