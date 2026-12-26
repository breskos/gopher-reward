# Open items before a release

What is open, in one place. Each item says who can close it and links the page with the details. The criteria for v1.0.0 are in [RELEASING.md](../RELEASING.md#criteria-for-v100); this list is the work towards them.

Status of 2026-12-26.

## 1. Only the maintainer can do these

| Item | Why it blocks | Where |
| --- | --- | --- |
| GitHub Actions do not start | Every run since 2026-12-25 fails before its first step: the account's payments failed or its spending limit is reached ("Billing & plans" in the GitHub settings). No pull request has a CI result until this is fixed. | GitHub settings |
| The repository is private | The Go module proxy and pkg.go.dev cannot read a private repository; a release needs it public. | [RELEASING.md](../RELEASING.md#5-go-module-proxy-and-pkggodev) |
| Merged remote branches | 39 branches on GitHub are merged into `main` and can be deleted; 3 are not merged (`feat/performance-v0.15`, `feat/sac-variants-v0.16`, `feat/v0.4-prioritized`) and need a decision. | `git branch -r --merged origin/main` |

## 2. Decisions on gates that are not met, or met only at the margin

Each of these is recorded as not met; nothing was changed to make it pass. The choice is to accept the limit as documented, or to fund more work.

| Gate | Result | Options | Where |
| --- | --- | --- | --- |
| Rainbow on cart-pole, v2 | met at the margin: IQM 457, exactly 70 % of the seeds; the interval reaches below 400; prioritized replay alone is as good | accept; or look into the seeds that lag (163, 270, 321) before calling the preset robust | [dqn](dqn.md#rainbow) |
| Constrained PPO v2 (training episodes) | cost met; return IQM 0.78 of 0.8: the stochastic policy loses return while it learns to stay near the centre. v3 (final policy) is met. | accept (v3 is the claim), or tune the training-time trade-off | [constraints](constraints.md#ppo) |
| TRPO on the unscaled pendulum | three of five fresh seeds miss −200; the scaled gate is met | accept the scaled gate, or work on the value scale | [policy gradients](policy-gradients.md) |
| GAIL, tuning seed 15 | fails under every setting tried; gate seeds 1 to 3 met | accept "unstable across seeds", or build a gradient penalty (needs second derivatives in gopher-learn) | [gail](gail.md) |
| CrossQ | faster than SAC on the pendulum only with β₁ 0.5 and 256 units; equal on the mountain car; the default is slower | make the paper's setting the default, or keep it named in the guide | [sac](sac.md) |
| Normalization, scaled inputs, first clause | the premise was wrong: PPO solves the scaled cart-pole without normalization; the shifted-input gate is met | accept as recorded | [normalization](normalization.md) |

## 3. Methodology

- **Gates under method 2.** The gates of PPO, A2C, TRPO, DQN, SAC, TD3, ARS, GAIL and HER were run on three seeds each (method 1). Method 2 (ten confirmation seeds, IQM and a share of 70 %) has been applied to the constrained gates, the multi-discrete gate and Rainbow. Re-running the others is a v1.0 criterion. [gates](gates.md)
- **One machine.** All gates ran on darwin/arm64. The workflow `Gates` can run one on linux/amd64 by hand once Actions work again; there is no schedule.
- **Across platforms.** Runs repeat bit for bit on one platform; across architectures fused multiply-add can change the last bits. No test compares two architectures yet. [environments](environments.md#reproducibility-across-platforms)
- **Mutation checks** are done by hand and recorded in the guides; there is no mutation-testing tool in the CI.
- **Fuzzing** covers the transition-log reader only; the checkpoint readers have corruption tests instead.
- **Examples check** (`go run ./internal/cmd/examplesets -check …`) needs the data repository and about 13 minutes, so it runs before a release, not in the CI.

## 4. Features

Not built (planned in the [roadmap](../ROADMAP.md)):

| Version | Feature |
| --- | --- |
| v0.28 | Advantage-weighted behaviour cloning (MARWIL) |
| v0.29 | Randomized ensembled double Q-learning (REDQ) |
| v0.30 | Asynchronous actors and learner with V-trace |
| v0.31 | Hyperparameter search without dependencies |
| v0.32 | Bandits with action features and neural bandits |
| v0.33 | Continuous bandit actions with adaptive partitions |
| v0.35 | Recurrent DQN with sequence replay |
| v0.36 | Random network distillation for exploration |
| v0.37 | State-dependent exploration for Gaussian policies |

Gaps in what is built:

- Metrics: no labels; the training loops do not export their progress; the counts of `agent.Stats` start at zero after a load. [metrics](metrics.md)
- Constraints: only PPO and SAC; one cost per environment. [constraints](constraints.md)
- Multi-discrete actions: no action masks together with them in `pg`. [policy gradients](policy-gradients.md#multi-discrete-actions)
- Checkpoints: recurrent PPO, GAIL, ARS and the offline learners have none; normalization statistics are saved separately (`ObsStats.Save`); a resume happens at update boundaries. [checkpoints](checkpoints.md)
- Rainbow uses quantile returns, not the categorical distribution. [dqn](dqn.md)

## 5. For v1.0.0

- **API review** of every exported name (naming, errors, zero values), with its changes in the last 0.x version.
- **Persistence:** the 1.0 readers must load the files of the last 0.x version; a test per format that reads a stored file of that version.
- **External, in gopher-learn:** batch normalization (for CrossQ as in the paper) and fewer goroutine hand-offs in the batch arithmetic of `nn` ([performance](performance.md)).

## Done in the last round

For orientation, what was open before and is closed now:

- Constrained gates that bind, for PPO and SAC, met under method 2; a PID multiplier; costs of the action.
- Rainbow gate v2 and its comparison with the single improvements, met.
- PPO, A2C and TRPO on multi-discrete actions (gate met); checkpoints of branching DQN.
- Agent metrics (`agent.Stats`, `agent.RegisterMetrics`).
- 95 % coverage in every package; the race detector and the 32-bit checks pass; the linter reports nothing.
- `go.mod` requires the tagged gopher-learn v0.15.0.
- The CI runs the short tests; gates have their own manual workflow.
- Examples for constrained learning and structured actions; 22 examples print their stored output.
- Pictures for the agent loop, gates, spaces and normalization.
