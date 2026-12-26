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

Method 2 (ten seeds, IQM and share):

| Gate | Test | Version | Seeds | Threshold | Result |
| --- | --- | --- | --- | --- | --- |
| Rainbow on cart-pole | `dqn` `TestRainbowGate` | 2 | 101–110 | greedy return IQM ≥ 400 | **met**, at the margin: IQM 457 [345, 498], exactly 70 % of seeds (163 and 270 and 321 miss) |
| Rainbow against its single improvements | `dqn` `TestRainbowComparisonGate` | 2 | 101–110 | IQM ≥ 0.9 × best single variant | **met**: 457.1 against 0.9 × 493.9 (prioritized replay alone); probability that the preset beats it 0.37 |
| Constrained PPO, cart-pole centre cost | `pg` `TestConstraintGate` | 3 | 111–120 | binds, cost ≤ 10, normalized return ≥ 0.8 (final policy) | **met**: cost IQM 4.09, return IQM 1.00, all seeds |
| Constrained PPO, cart-pole centre cost | — | 2 | 101–110 | as version 3, on training episodes | not met: cost met (IQM 8.96, 80 %), return IQM 0.78 (40 %) |
| Constrained SAC, pendulum torque cost | `sac` `TestConstraintGate` | 2 | 101–110 | binds, cost ≤ 40, normalized return ≥ 0.8 | **met**: unconstrained cost IQM 77.4, constrained 39.2 (80 %), return IQM 1.00 |
| PPO on multi-discrete actions (dials) | `pg` `TestMultiDiscreteGate` | 1 | 101–110 | greedy return IQM ≥ 9 of 10 | **met**: IQM 10, all seeds |

Method 1 (a threshold on each of a few seeds). These gates have not been run again under method 2:

| Gate | Test | Seeds | Result |
| --- | --- | --- | --- |
| Rainbow on cart-pole, version 1 | — | 1–3 | not met: 449.5, 500.0, 143.0 (400 on every seed) |
| Constrained PPO, pendulum speed cost, version 1 | — | 1–3 | cost met, return not met; the task is not learned (see above) |
| Constrained SAC, pendulum speed cost, version 1 | — | 1–3 | met, but the limit did not bind |
| Constrained SAC, speed cost, binding limit 4 | — | 7–9 | not met: 7.8, 8.9, 9.0 |
| Branching DQN on the dials | `dqn` `TestBranchingGate` | 1–3 | met: 9.65, 9.71, 9.62 (8.5 required) |
| Sequential off-policy estimators on a chain | `ope` `TestSequentialEstimatorsOnTheChainGate` | 50 logs | met |
| Observation normalization, scaled inputs | `pg` `TestObservationNormalizationGate` | 1–3 | first clause not met (PPO solves the scaled task without normalization; the premise was wrong), second clause met |
| Observation normalization, shifted inputs | `pg` `TestObservationOffsetGate` | 1–3 | met |
| ARS on cart-pole and the pendulum | `ars` `TestARSSolvesCartPole`, `TestARSSolvesPendulum` | 1–3; 61–65 | met (the pendulum after four failed seed sets, recorded in [ARS](ars.md)) |
| TRPO on cart-pole and the scaled pendulum | `pg` `TestTRPOSolvesCartPole`, `TestTRPOSolvesPendulum` | 1–3 | met; on the unscaled pendulum three of five fresh seeds miss −200 |
| GAIL on the pendulum | `gail` `TestGAILMatchesTheExpertOnPendulum` | 1–3 | met; tuning seed 15 fails under every setting tried |
| CrossQ against SAC on the pendulum | `sac` `TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum` | 81–86 | met for β₁ 0.5 and 256 units; on the mountain car equal, not faster |
| HER: TD3 online, SAC online, DQN on the grid, offline | `her` gate tests | 41–43; 51–53; 1–3 | met |

Older quality tests (`TestPPOSolvesCartPole`, `TestSACSwingsUpPendulum`, `TestTD3SwingsUpPendulum` and others, skipped under `-short`) check that a learner solves its task on one or a few seeds; they are smoke tests of learning, not gates in the sense of this page.

## Open

- The method-1 gates above have not been run under method 2. Before v1.0 the gates of the main learners (PPO, SAC, TD3, DQN) should be run on ten confirmation seeds.
- The gates ran on one machine (darwin/arm64). The workflow `Gates` runs one by hand on GitHub; there is no schedule, and the gates have not been run on linux/amd64.
