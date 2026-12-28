# Open items before a release

What is open, in one place. Each item says who can close it and links the page with the details. The criteria for v1.0.0 are in [RELEASING.md](../RELEASING.md#criteria-for-v100); this list is the work towards them.

Status of 2026-12-28.

## 1. Before a release

| Item | Why it blocks | Where |
| --- | --- | --- |
| First tag | Nothing is tagged yet. The repository is public and the CI runs again (since 2026-12-27), so a 0.x release can be made now; v1.0.0 needs the items below. | [RELEASING.md](../RELEASING.md) |
| gopher-learn v0.16 and v1.0 | Batch normalization (for CrossQ as in the paper) is being built in gopher-learn; v1.0 of gopher-reward waits for gopher-learn v1.0, since `nn.Network` is part of this API. | [api-review](api-review.md#1-types-of-gopher-learn-in-the-public-api-decide-before-10) |

## 2. Decisions on gates that are not met, or met only at the margin

Each of these is recorded as it ran; no gate was changed to make it pass. Where a learner was fixed, the gate ran again as a new version on fresh seeds and the old result stays recorded. The choice is to accept the limit as documented, or to fund more work.

| Gate | Result | Options | Where |
| --- | --- | --- | --- |
| Rainbow on cart-pole, v2 | met at the margin: IQM 457, exactly 70 % of the seeds; the interval reaches below 400; prioritized replay alone is as good | accept; or look into the seeds that lag (163, 270, 321) before calling the preset robust. The categorical preset (v0.40) met its own gate on every seed of the same set (IQM 500) | [dqn](dqn.md#rainbow) |
| Constrained PPO v2 (training episodes) | cost met; return IQM 0.78 of 0.8: the stochastic policy loses return while it learns to stay near the centre. v3 (final policy) is met. | accept (v3 is the claim), or tune the training-time trade-off | [constraints](constraints.md#ppo) |
| TRPO on the unscaled pendulum | three of five fresh seeds miss −200; the scaled gate is met | accept the scaled gate, or work on the value scale | [policy gradients](policy-gradients.md) |
| CrossQ | v2 not met: with β₁ 0.5 and 256 units the median is 4,600 steps to −200 against 5,200 for SAC, but the probability of being faster, 0.74 [0.48, 0.95], is not above 0.5 at the lower end; paired, CrossQ needs about 10 % fewer steps, which ten seeds cannot show; layer norm stands in for the paper's batch norm | accept "probably faster, not shown"; or batch norm in gopher-learn, then a new version | [sac](sac.md) |
| Asynchronous learner (v0.30) | v2 met on the seeds 111 to 120: with steps of 200 µs four actors run 4.05 times the steps a second of one, and learn as well (IQM 500 against 500). v1 tested throughput on an environment whose steps cost nothing, where the single learner is the bottleneck | none; the learner is not faster on cheap environments, as the guide says | [async](async.md) |
| RND (v0.36) | v2 met at the margin on the seeds 111 to 120: 7 of 10 greedy policies reach the goal; the bonus finds it sooner, 0.80 [0.52, 1.00]. v1 kept the bonus constant, which made ending at the goal costly; `DecaySteps` fixes that | accept; or a longer budget | [exploration](exploration.md) |
| gSDE against the default Gaussian (v0.37) | the gate (−200) is met; the default is better on the pendulum (probability that gSDE is better 0.12) | accept as reported; gSDE is an option, not the default | [exploration](exploration.md) |
| ARS on cart-pole | v3 met on the seeds 111 to 120: every seed 500. v2 failed through a bug: a linear policy started from random weights, where on some seeds no perturbation changed an action; it now starts at zero, as in the paper | none | [ars](ars.md) |
| DQN on cart-pole | met at the margin: IQM 381 against 200, exactly 70 % of the seeds; three seeds stay near 100; with `KeepBest` every seed reaches 500 | accept, and recommend `KeepBest` in the guide | [dqn](dqn.md) |

## 3. Methodology

- **Gates under method 2.** Every gate of the main learners (PPO, A2C, TRPO, DQN, SAC, TD3, DDPG) and of ARS, HER, CrossQ and the observation offset ran on the ten confirmation seeds (all main learners met; ARS on cart-pole after a fix in its version 3, CrossQ not), and every new gate of v0.28 to v0.37 was declared under method 2. No method-1 gate remains: the sequential estimators of `ope` and the normalization gate ran their version 2 under method 2, both met. [gates](gates.md)
- **Two platforms for the main learners.** Their gates ran on darwin/arm64 and on linux/amd64 (all met on both); the other gates on darwin/arm64 only. The workflow `Gates` runs one by hand; there is no schedule.
- **Across platforms.** Runs repeat bit for bit on one platform; across architectures fused multiply-add can change the last bits. No test compares two architectures yet. [environments](environments.md#reproducibility-across-platforms)
- **Mutation checks** are done by hand and recorded in the guides; there is no mutation-testing tool in the CI.
- **Fuzzing** covers the transition-log reader only; the checkpoint readers have corruption tests instead.
- **Examples check** (`go run ./internal/cmd/examplesets -check …`) needs the data repository and about 13 minutes, so it runs before a release, not in the CI.

## 4. Features

Every version of the roadmap up to v0.38 is built; v0.39 waits for gopher-learn v1.0. Gaps in what is built:

- Metrics: no labels on histograms; the training loops report through `Config.Progress`, which `metrics.Training` turns into gauges. [metrics](metrics.md)
- Constraints: not for TD3 and the offline learners; the gates are for one cost with PPO and SAC, and A2C, TRPO and several costs are tested for correctness only. [constraints](constraints.md)
- Checkpoints: `async` (not reproducible) and runs with `pg.Config.Intrinsic` have none; normalization statistics are saved separately (`ObsStats.Write`); a resume happens at update boundaries. [checkpoints](checkpoints.md)
- Neural bandits: the neural-linear form only; NeuralUCB proper needs per-sample weight gradients from gopher-learn. [bandits](bandits.md#actions-described-by-features)
- Recurrent DQN: windows from the stored state (v0.40) are experimental, with no claim; at delay 100 recurrent DQN stays at chance with and without them. [temporal](temporal.md#stored-state-experimental)
- `async`: one machine, runs are not reproducible; box actions (v0.40) have no gate and do not learn the pendulum. [async](async.md#box-actions-v040)
- RND: the intrinsic value head (v0.39) is experimental; on the development seeds it was not better than the added bonus, and no gate claims it. [exploration](exploration.md)

## 5. For v1.0.0

- **API review:** done; proposals 2 to 9 are built in v0.38 ([api-review](api-review.md)), proposal 1 is gopher-learn v1.0.
- **Persistence:** every saved format has a read test against a stored file ([checkpoints](checkpoints.md#stored-formats)); the last 0.x version must store its files once more if a format changes.
- **External, in gopher-learn:** batch normalization (for CrossQ as in the paper) and fewer goroutine hand-offs in the batch arithmetic of `nn` ([performance](performance.md)).

## Done in the last round

For orientation, what was open before and is closed now:

- The versions v0.28 to v0.33 and v0.35 to v0.37: MARWIL, REDQ, asynchronous actors with V-trace, hyperparameter search, bandits with action features and over intervals, recurrent DQN, RND with a sparse grid, gSDE.
- The gates of the main learners under method 2, and the method-2 gates recorded before run once more.
- Read tests of every stored format, against files in `testdata/formats`.
- The API review, and its proposals 2 to 9 (v0.38).
- The diagnosis of the gates that were not met; ARS, GAIL, RND and the asynchronous learner met in new versions on fresh seeds.
- GAIL removed (v0.39): without a gradient penalty, which gopher-learn will not provide, it stayed unstable across seeds; its results stay in [gates](gates.md).
- v0.40, the work that needs no change in gopher-learn: the categorical distribution (C51) with `dqn.Categorical` and `dqn.RainbowCategorical`, gate met; windows from the stored recurrent state; box actions for `async`; constraints for A2C and TRPO and several costs with a limit each in `pg` and `sac`; the trunk-and-head learner of DQN and `Log.Append` without per-sample allocations; tuned configurations for cart-pole and the grid goal, both gates met.
- The remote branches: the three that were not merged were already in `main` (two with no difference, one with the same patch merged under another commit); every branch except `main` is deleted.
