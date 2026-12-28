# Open items and known limits

What is open, in one place, since the release of v1.0.0. Each item says who can close it and links the page with the details. The criteria v1.0.0 met are in [RELEASING.md](../RELEASING.md#criteria-for-v100).

Status of 2026-12-28.

## 1. Release

| Item | State | Where |
| --- | --- | --- |
| v1.0.0 | Released on 2026-12-28, the first tag; the criteria of [RELEASING.md](../RELEASING.md#criteria-for-v100) are met: the API review is done, the main learners' gates ran under method 2, every package is at 95 % coverage, the examples print their stored outputs and every saved format has a read test against a stored file. | [CHANGELOG.md](../CHANGELOG.md) |
| gopher-learn | Decided 2026-12-28: v1.0 builds on gopher-learn v0.21.0, which has everything this module needs (batch normalization, batch gradients, parameter gradients, the worker pool). Not a blocker; the accepted risk is that a breaking change of `nn.Network` in gopher-learn would need a new major version of gopher-reward. | [api-review](api-review.md#1-types-of-gopher-learn-in-the-public-api-decide-before-10) |

## 2. Decisions on gates that are not met, or met only at the margin

Decided on 2026-12-28: a gate that fails on its seeds or its budget, and not because the learner is wrong, is accepted as documented and ships. More budget was measured for each on fresh development seeds in v0.41; it met the unscaled TRPO gate in a new version and did not help the others. Each of these is recorded as it ran; no gate was changed to make it pass. Where a learner was fixed, the gate ran again as a new version on fresh seeds and the old result stays recorded. The choice is to accept the limit as documented, or to fund more work.

| Gate | Result | Options | Where |
| --- | --- | --- | --- |
| Rainbow on cart-pole, v2 | met at the margin: IQM 457, exactly 70 % of the seeds; the interval reaches below 400; prioritized replay alone is as good. Accepted (2026-12-28): more budget does not help (5 of 8 development seeds at 160,000 steps against 6 of 8 at 80,000) | none; use the categorical preset when it must be reliable | [dqn](dqn.md#rainbow) |
| Constrained PPO v2 (training episodes) | accepted (2026-12-28): cost met; return IQM 0.78 of 0.8, the stochastic policy loses return while it learns to stay near the centre. v3 (final policy) is met. More budget does not help: at 600,000 steps the return is reached, but the unconstrained policy stays near the centre too, so the limit stops binding (development seeds 41 to 48) | none | [constraints](constraints.md#ppo) |
| TRPO on the unscaled pendulum | v2 met (v0.41): with normalized values and 400,000 steps every seed of 111 to 120 reaches −200 (IQM −154); v1 at 200,000 steps missed it on three of five seeds | none | [policy gradients](policy-gradients.md) |
| CrossQ | v3 met (v0.41): with batch normalization as in the paper, CrossQ is faster than SAC on every seed of 111 to 120 (medians 3,500 against 5,700 steps, 0.99 [0.97, 1.00]); v2 with layer norm was not met. The gate counts environment steps; a CrossQ update costs about 13 times a SAC update | none; with layer norm CrossQ stays experimental | [sac](sac.md#crossq-with-batch-normalization) |
| Asynchronous learner (v0.30) | v2 met on the seeds 111 to 120: with steps of 200 µs four actors run 4.05 times the steps a second of one, and learn as well (IQM 500 against 500). v1 tested throughput on an environment whose steps cost nothing, where the single learner is the bottleneck | none; the learner is not faster on cheap environments, as the guide says | [async](async.md) |
| RND (v0.36) | v2 met at the margin on the seeds 111 to 120: 7 of 10 greedy policies reach the goal; the bonus finds it sooner, 0.80 [0.52, 1.00]. v1 kept the bonus constant, which made ending at the goal costly; `DecaySteps` fixes that. Accepted (2026-12-28): more budget does not help, 16 of 16 development seeds at 200,000 steps, fewer at 400,000. | none | [exploration](exploration.md) |
| gSDE against the default Gaussian (v0.37) | the gate (−200) is met; the default is better on the pendulum (probability that gSDE is better 0.12) | accept as reported; gSDE is an option, not the default | [exploration](exploration.md) |
| ARS on cart-pole | v3 met on the seeds 111 to 120: every seed 500. v2 failed through a bug: a linear policy started from random weights, where on some seeds no perturbation changed an action; it now starts at zero, as in the paper | none | [ars](ars.md) |
| DQN on cart-pole | met at the margin: IQM 381 against 200, exactly 70 % of the seeds; three seeds stay near 100; with `KeepBest` every seed reaches 500. Accepted (2026-12-28): more steps do not cure the forgetting (4 of 8 development seeds at 320,000 steps); `KeepBest` does, and the guide recommends it. | none | [dqn](dqn.md) |

## 3. Methodology

- **Gates under method 2.** Every gate of the main learners (PPO, A2C, TRPO, DQN, SAC, TD3, DDPG) and of ARS, HER, CrossQ and the observation offset ran on the ten confirmation seeds (all main learners met; ARS on cart-pole after a fix in its version 3, CrossQ in its version 3 with batch normalization), and every new gate of v0.28 to v0.37 was declared under method 2. No method-1 gate remains: the sequential estimators of `ope` and the normalization gate ran their version 2 under method 2, both met. [gates](gates.md)
- **Two platforms for the main learners.** Their gates ran on darwin/arm64 and on linux/amd64 (all met on both); the other gates on darwin/arm64 only. The workflow `Gates` runs one by hand; there is no schedule.
- **Across platforms.** Runs repeat bit for bit on one platform; across architectures fused multiply-add can change the last bits. No test compares two architectures yet. [environments](environments.md#reproducibility-across-platforms)
- **Mutation checks** are done by hand and recorded in the guides; there is no mutation-testing tool in the CI.
- **Fuzzing** covers the transition-log reader only; the checkpoint readers have corruption tests instead.
- **Examples check** (`go run ./internal/cmd/examplesets -check …`) needs the data repository and about 13 minutes, so it runs before a release, not in the CI.

## 4. Features

Every version of the roadmap up to v1.0.0 is built. Gaps in what is built, candidates for 1.x versions:

- Metrics: no labels on histograms; the training loops report through `Config.Progress`, which `metrics.Training` turns into gauges. [metrics](metrics.md)
- Constraints: not for TD3 and the offline learners; the gates are for one cost with PPO and SAC, and A2C, TRPO and several costs are tested for correctness only. [constraints](constraints.md)
- Checkpoints: `async` (not reproducible) and runs with `pg.Config.Intrinsic` have none; normalization statistics are saved separately (`ObsStats.Write`); a resume happens at update boundaries. [checkpoints](checkpoints.md)
- Neural bandits: NeuralUCB (v0.41) takes the diagonal of its matrix, as the paper's code does; over all rounds of the bump task it earns less than the neural-linear model. [bandits](bandits.md#actions-described-by-features)
- Recurrent DQN: windows from the stored state (v0.40) are experimental, with no claim; at delay 100 recurrent DQN stays at chance with and without them. [temporal](temporal.md#stored-state-experimental)
- `async`: one machine, runs are not reproducible; box actions (v0.40) have no gate and do not learn the pendulum. [async](async.md#box-actions-v040)
- RND: the intrinsic value head (v0.39) is experimental; on the development seeds it was not better than the added bonus, and no gate claims it. [exploration](exploration.md)

## 5. v1.0.0, done

- **API review:** done; proposals 2 to 9 are built in v0.38 ([api-review](api-review.md)), proposal 1 is decided: v1.0 on gopher-learn v0.21.0.
- **Persistence:** every saved format has a read test against a stored file ([checkpoints](checkpoints.md#stored-formats)); from v1.0.0 on these files are the formats that later 1.x versions must keep reading.
- **External, in gopher-learn:** nothing open; batch normalization and the worker pool came with v0.21 ([performance](performance.md#v041-the-worker-pool-of-gopher-learn-v021)).

## Done in the last round

For orientation, what was open before and is closed now:

- The versions v0.28 to v0.33 and v0.35 to v0.37: MARWIL, REDQ, asynchronous actors with V-trace, hyperparameter search, bandits with action features and over intervals, recurrent DQN, RND with a sparse grid, gSDE.
- The gates of the main learners under method 2, and the method-2 gates recorded before run once more.
- Read tests of every stored format, against files in `testdata/formats`.
- The API review, and its proposals 2 to 9 (v0.38).
- The diagnosis of the gates that were not met; ARS, GAIL, RND and the asynchronous learner met in new versions on fresh seeds.
- GAIL removed (v0.39): without a gradient penalty, which gopher-learn will not provide, it stayed unstable across seeds; its results stay in [gates](gates.md).
- v0.41, gopher-learn v0.21: CrossQ with batch normalization, gate version 3 met on every seed; NeuralUCB, gate met; `export` reads batch normalization; training allocates as much on twelve processors as on one; v1.0 builds on gopher-learn v0.21.0.
- v0.40, the work that needs no change in gopher-learn: the categorical distribution (C51) with `dqn.Categorical` and `dqn.RainbowCategorical`, gate met; windows from the stored recurrent state; box actions for `async`; constraints for A2C and TRPO and several costs with a limit each in `pg` and `sac`; the trunk-and-head learner of DQN and `Log.Append` without per-sample allocations; tuned configurations for cart-pole and the grid goal, both gates met.
- The remote branches: the three that were not merged were already in `main` (two with no difference, one with the same patch merged under another commit); every branch except `main` is deleted.
