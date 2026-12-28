# Change Log
All notable changes to this project will be documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows [semantic versioning](https://semver.org) from v1.0.0 on.

## [1.0.0] — 2026-12-28

The first release, with a stable API: reinforcement learning in pure Go for agents that keep learning inside a Go service. It contains all the work of the development versions v0.1.0 to v0.41.0 below, which were never tagged. Requires Go 1.24 or later and gopher-learn v0.21.0.

### Highlights

- **Agents in production** (`agent`): decisions with their probabilities, rewards that arrive later, drift detection, a policy swap that is guarded by an off-policy check on the data the old policy collected, persistence and metrics.
- **Learners with one shape**: `Train(ctx, env, Config)`, `Config.Progress`, `Result.Policy()`, `Write`/`Read` and checkpoints that resume bit for bit.
  - Policy gradients (`pg`): PPO, A2C and TRPO on discrete, continuous and multi-discrete actions, with action masks, constraints and gSDE.
  - Value-based (`dqn`): DQN with double, dueling, n-step, noisy, prioritized, quantile and categorical variants, the Rainbow presets and branching DQN.
  - Continuous control: SAC with TQC, CrossQ (with batch normalization) and REDQ (`sac`); TD3 and DDPG (`td3`); augmented random search (`ars`).
  - Goals, memory and exploration: hindsight replay (`her`), GRU and LSTM policies and recurrent DQN (`recurrent`), random network distillation (`rnd`).
  - Offline learning (`offline`): behaviour cloning, MARWIL, CQL, IQL, BCQ, TD3+BC.
  - Asynchronous actors with V-trace (`async`).
- **Bandits** (`bandit`): epsilon-greedy, LinUCB and Thompson sampling; shared LinUCB, a neural-linear model and NeuralUCB over action features; an adaptive partition of an interval.
- **Evaluation you can trust**: off-policy estimators (`ope`), interquartile means, bootstrap intervals and performance profiles across seeds (`stats`), and quality gates on environments whose best policy is known ([docs/gates.md](docs/gates.md)).
- **Tooling**: ONNX export and reading of dense, GRU and LSTM networks with layer and batch normalization (`export`), hyperparameter search (`tune`), metrics in the exposition format (`metrics`), and the `gopher-reward` command (`train`, `eval`, `serve`, `version`).
- **Embeddable**: no cgo, no GPU, no dependency besides the standard library and gopher-learn; builds for 32-bit platforms and WebAssembly.

### Compatibility

- From this version on, a minor or patch version does not break the exported API of any package outside `internal/`, and the formats this version writes (agents, bandits, checkpoints, statistics, logs, ONNX) stay readable; each has a read test against a stored file.
- Options marked *Experimental* in their doc comments keep their API, but no met gate backs their claims: `sac.Config.CrossQ` without `BatchNorm`, `sac.Config.Quantiles`, `pg.Config.GSDE`, `pg.Config.Intrinsic`, `recurrent.DQNConfig.StoredState` and the package `rnd`.
- Coming from an untagged development version: the breaking changes and their migration are listed below, most of them in v0.38.0.

### Known limits

The [status table of the roadmap](ROADMAP.md#status-what-works-today-and-what-does-not-yet) lists them by area, and [docs/open-items.md](docs/open-items.md) has the gate decisions. In short: DQN and the quantile Rainbow preset meet their cart-pole gates at the margin (`KeepBest` and the categorical preset meet them on every seed), constrained PPO loses return near the limit while it trains, RND meets its gate at the margin, and CrossQ is faster than SAC in environment steps only with batch normalization, at about 13 times the cost per update.

### Added since v0.41.0

- `gopher-reward version` prints the versions of gopher-reward, gopher-learn and Go the binary was built with.
- [SECURITY.md](SECURITY.md): supported versions and how to report a vulnerability.
- The README has install and stability sections.
- `pg.Config.Intrinsic` and `recurrent.DQNConfig.StoredState` are marked experimental in their doc comments, as their guides already said.

## Development versions before 1.0.0

The versions below were built one after another on `main` and never tagged; they are kept as the record of what changed and of every gate result.

## v0.41.0, gopher-learn v0.21

### Added
- **CrossQ with batch normalization** (`sac.Config.BatchNorm`), as in the
  paper: the critics see (s, a) and (s', a') as one batch, the target comes
  from the batch's statistics without a gradient. Version 3 of the CrossQ
  gate is met: faster than SAC on every seed of 111 to 120 (medians 3,500
  against 5,700 steps to −200; 0.99 [0.97, 1.00]). `sac.Config.CrossQ` with
  batch normalization is no longer experimental; with layer normalization it
  is.
- **NeuralUCB** in `bandit` (`NewNeuralUCB`, `Width`, `Write`,
  `ReadNeuralUCB`): the confidence bound on the gradient of the network with
  respect to all its weights, through `nn.Network.ParameterGradient`. Its gate
  is met (IQM 0.997 of the oracle on the bump task, every seed); over all
  rounds it earns less than the neural-linear model, which the guide says.
- **More budget for the gates met at the margin or not met**, measured on fresh
  development seeds: it meets TRPO on the unscaled pendulum in version 2 of its
  gate (normalized values, 400,000 steps, every seed, IQM −154). It does not
  help DQN and Rainbow on cart-pole (they forget with longer training), RND
  (16 of 16 development seeds at the old budget) or the training-time clause of
  constrained PPO (at 600,000 steps the unconstrained policy stays near the
  centre too, so the limit stops binding); those are accepted as documented.
  `gate.ThirdSeeds` (121 to 130) for a third version of a gate.
- Examples `crossq` and `neural-bandit`; the examples check runs 23.
- `export.ReadNetwork` reads `BatchNormalization`, of the inputs and of the
  sums, as gopher-learn writes it.
- `internal/budget.MallocsOn` and `TestSeveralProcessorsAllocateNoMore`.
- Stored formats for NeuralUCB, for networks with batch normalization in
  ONNX, and for a CrossQ checkpoint with batch normalization.

### Changed
- `go.mod` requires gopher-learn v0.21.0 (was v0.15.0). The results of every
  learner are the same bit for bit. Training allocates as much on twelve
  processors as on one: DQN 12.6 per step instead of 77.6, SAC 235.5 instead
  of 660.7.
- `NeuralLinear` and `NeuralUCB` share their training loop; the results of
  `NeuralLinear` do not change.
- A SAC checkpoint is refused when its critics are normalized otherwise than
  the config builds them.

## v0.40.0, work that needs no change in gopher-learn

### Added
- **Categorical return distribution (C51)** in `dqn`: `Config.Atoms`, `VMin`
  and `VMax`; the value function of such a run is the new `dqn.Categorical`
  (`Predict`, `Distribution`, `Write`, `dqn.ReadCategorical`) in
  `Result.Categorical`. `dqn.Values` is the interface that `Greedy` and
  `MaskedGreedy` now take. `dqn.RainbowCategorical(vmin, vmax)` is the Rainbow
  preset with 51 atoms; its gate is met on every confirmation seed (IQM 500).
- **Stored recurrent state** for recurrent DQN (`DQNConfig.StoredState`,
  experimental): the burn-in of a window starts from the state the actor had.
  No claim that it learns better.
- **Box actions in `async`**: a Gaussian policy with the V-trace ratio of its
  densities. No gate.
- **Constraints for A2C and TRPO**, and **several costs with a limit each**:
  `env.WithCosts` and `env.CostsReporter`; `Config.Constraints` in `pg` and
  `sac`, with `Iteration.Costs`, `Iteration.Lambdas`, `Result.Lambdas` and, in
  `sac`, `Result.AllCosts`; `transition.Transition.Costs`.
- **Tuned configurations** for DQN on cart-pole (20,000 steps) and for DQN
  with the hindsight hook on the grid goal (5,000 steps), each with a gate
  declared before its run and met: cart-pole IQM 466 against 142 (probability
  of improvement 0.90 [0.70, 1.00], one seed below the default); grid goal
  success 0.993 against 0.43 to 0.74. A first cart-pole search that did not
  hold on held-out seeds is recorded in [docs/tune.md](docs/tune.md).
- Stored formats for the categorical checkpoint and value function, for
  recurrent DQN with stored states, and for `pg` and `sac` with two
  constraints.

### Changed
- `dqn.Greedy` and `dqn.MaskedGreedy` take a `dqn.Values` instead of an
  `*nn.Network`; a network still satisfies it, so calls do not change.
- The trunk-and-head learner of DQN reuses its buffers and its predictions:
  Rainbow allocates 24.5 times per step instead of 565, with the same results
  bit for bit. A full `transition.Log` appends without allocating.
- A `pg.Constraint` no longer needs `Method: pg.PPO`.

## v0.39.0

### Added
- **Checkpoints for the remaining learners**, with the same exactness as the
  others and stored format v1: `ars.Resume`; `offline.ResumeBehaviourCloning`,
  `ResumeDiscrete`, `ResumeContinuousIQL` and `ResumeMARWIL` with one
  `offline.Checkpoint`; `recurrent.Resume` (GRU, LSTM, Gaussian) and
  `recurrent.ResumeDQN` with the sequence replay.
- **Saving the feature and interval bandits:** `SharedLinUCB.Write`,
  `NeuralLinear.Write` and `Interval.Write` with `bandit.ReadSharedLinUCB`,
  `ReadNeuralLinear` and `ReadInterval`; a read learner continues exactly.
- **Intrinsic value head (experimental):** `pg.Config.Intrinsic` gives PPO,
  A2C and TRPO a second critic for an intrinsic reward with its own discount;
  `rnd.WrapIntrinsic` reports the bonus apart through the new
  `env.IntrinsicReporter`. Not better than the added bonus on the development
  seeds, so no gate claims it.
- **Action masks on multi-discrete actions** in `pg` (PPO, A2C, TRPO) and in
  branching DQN: one entry per choice of every dimension, each dimension
  restricted on its own; `pg.MaskedMultiGreedy`, `dqn.MaskedBranchGreedy`.
- **Metrics with labels and for training loops:** `Registry.NewCounterVec`
  and `NewGaugeVec` with `With(values...)`; `metrics.NewTraining` with the
  gauges of a training loop, set from a learner's `Progress` callback.
- **`agent.Stats` survives a load:** `Agent.Write` saves the counts and
  `agent.Read` restores them; a state written before has none and starts at
  zero.
- **Experimental marks** in the documentation of `sac.Config.CrossQ` and
  `Quantiles`, `pg.Config.GSDE` and package `rnd`.

### Changed
- The ope sequential gate and the observation-normalization gate are version
  2 under method 2 (seeds 101 to 110), both met; the main learners' gates are
  met on linux/amd64 too. See [docs/gates.md](docs/gates.md).
- The offline learners copy into their target networks in place instead of
  cloning them; the results are unchanged.

### Removed
- **`gail`**, with `examples/gail` and its guide. Without a gradient penalty on
  the discriminator, which needs second derivatives that gopher-learn will not
  provide, the imitator stayed unstable across seeds: version 3 of its gate met
  only at the margin, with three of ten seeds far from the expert. Its results
  stay in [docs/gates.md](docs/gates.md) and the roadmap as the record.

## v0.38.0, one shape for every learner; gate fixes

**Breaking.** The proposals of the [API review](docs/api-review.md) are in,
without deprecated aliases: there had been no tagged release yet, so callers
move once. Every learner now trains with `Train(ctx, env, Config)` and
reports progress through `Config.Progress`; every result gives the policy to
deploy with `Policy()`; every package marks a rejected configuration with
`ErrConfig`; streams are `Write`/`Read`, files `Save`/`Load`.

### Migration

| Before | After |
| --- | --- |
| `pg.Train(ctx, e, cfg, progress)`, `pg.Resume(ctx, e, cfg, cp, progress)` | `pg.Train(ctx, e, cfg)`, `pg.Resume(ctx, e, cfg, cp)` with `cfg.Progress = progress` |
| `ars.Train(ctx, pool, cfg, progress)` | `ars.Train(ctx, pool, cfg)` with `cfg.Progress` |
| `gail.Train(ctx, e, demos, cfg, progress)` | `gail.Train(ctx, e, demos, cfg)` with `cfg.Policy.Progress` |
| `pg.Greedy(res.Actor)`, `pg.Mean(...)`, `pg.MaskedGreedy(...)`, `pg.MultiGreedy(...)` on a result | `res.Policy()` (the helpers stay for networks of your own) |
| `dqn.Greedy(res.Q)`, `sac.Deterministic(res)`, `td3.Deterministic(res)`, `async.Greedy(res.Actor)` | `res.Policy()` |
| `offline` `DiscreteResult.Policy` (a field) | `DiscreteResult.Policy()` |
| `offline` `ContinuousResult.Policy(obs)` | `ContinuousResult.Act(obs)`, or `Policy()` for `eval.Run` |
| `recurrent` `Result.Policy`, `DQNResult.Policy` (the network) | `Result.Net`, `DQNResult.Net`; `Policy()` returns an `eval.Stateful` |
| `recurrent.Evaluate(e, res.Policy, n, seed)` | `eval.RunStateful(ctx, e, res.Policy(), eval.Config{Episodes: n, Seed: seed})` |
| `ope.Policy` | `ope.Probabilities` |
| `ope.FQE(data, target, cfg)` | `ope.FQE(ctx, data, target, cfg)` |
| `bandit.Save(l, w)`, `bandit.Load(r)` | `bandit.Write(w, l)`, `bandit.Read(r)` |
| `(*agent.Agent).Save(w)`, `agent.Load(r, cfg)` | `Write(w)`, `agent.Read(r, cfg)` |
| `(*env.ObsStats).Save(w)`, `env.LoadObsStats(r)` | `Write(w)`, `env.ReadObsStats(r)` |
| `(*transition.Log).Encode(w)`, `transition.Decode(r)` | `Write(w)`, `transition.Read(r)` (`Save` and `Load` with a path are unchanged) |
| `export.Network`, `export.GRU`, `export.LSTM` | `export.WriteNetwork`, `export.WriteGRU`, `export.WriteLSTM` |
| `tune.Study.WriteJSON(w)` | `Write(w)` |
| `dqn.Config.TargetTau` | `dqn.Config.Tau` |
| `offline` `BCConfig`, `DiscreteConfig`, `ContinuousConfig`, `MARWILConfig` `.Steps` | `.TotalSteps` (results keep `Steps`) |
| `dqn.Targets`, `dqn.HuberGradient` | unexported; they were internals |

### Added
- **`Config.Progress`** for `dqn`, `sac`, `td3` (`Episode` after every training episode), `recurrent` (`Iteration` per update of `Train`, `Episode` for `TrainDQN`), `async` (`Iteration` per update, with the lag) and `offline` (`Iteration` every `ReportEvery` = 1,000 gradient steps and at the end).
- **`Policy()` on every result**: greedy for discrete actions, masked when a mask was set, the mean or deterministic action for a box, one choice per dimension for multi-discrete actions.
- **`eval.Stateful` and `eval.RunStateful`** for policies with memory.
- **`ErrConfig`** in `agent`, `ars`, `async`, `bandit`, `dqn`, `gail`, `offline`, `ope`, `pg`, `recurrent`, `rnd`, `sac`, `td3` and `tune`: `errors.Is(err, pkg.ErrConfig)` tells a rejected configuration from a failed run; the message is unchanged.
- **`rnd.Config.DecaySteps`**: the bonus falls linearly to zero, so that a learner ends on the task's own reward.

### Fixed
- **`ars`:** a linear policy starts at zero, as in the paper. From random weights some seeds never moved: every perturbation played the same action and the update stayed zero. Cart-pole gate version 3 met on the seeds 111 to 120, every seed 500.
- **`gail`:** the discriminator keeps one Adam optimizer for the run. A new one at every step made each step a sign step of the learning rate. The defaults are now the gate's setting ({16}, 1e-3, 10 steps). Gate version 3 met at the margin (IQM −33 against −50, exactly 70 %).
- **`pg`, `dqn`, `sac`, `td3`, `recurrent`, `rnd`:** a nil environment gave a nil-pointer panic; it is now an error.
- **`export`** errors begin with `export:`, not `onnx:`.

### Gates
- RND version 2 with `DecaySteps` met at the margin; the asynchronous learner version 2 (throughput with slow steps, and no loss of quality) met. The diagnosis of every gate that was not met, a bug or a gate that asked the wrong thing, is in [docs/gates.md](docs/gates.md#new-versions-after-the-diagnosis-seeds-111-to-120-declared-2026-12-27). CrossQ is still not shown faster than SAC; the effect is about 10 % and the comparison is correct.

## v0.28.0 to v0.37.0, gates of the main learners under method 2, read tests

No breaking API changes. New packages `async`, `rnd` and `tune`; new learners and options in `offline`, `sac`, `bandit`, `recurrent`, `pg` and `envs`.

### Added
- **v0.28 `offline.MARWIL`:** behaviour cloning weighted by the exponential of the normalized advantage, for discrete and continuous actions. Gate met: 6.8 times the greedy return of behaviour cloning on random cart-pole logs. [docs/offline.md](docs/offline.md#advantage-weighted-cloning-marwil)
- **v0.29 REDQ in `sac`:** `Config.REDQ` with `Critics` (default 10) and `Subset` (default 2): the target is the minimum over a random subset of the critics, drawn per sample; the actor follows the mean of all. Gate met: with five updates per step REDQ reaches −200 on the pendulum after a median of 3,100 steps against 5,200 for SAC, faster on every confirmation seed. [docs/sac.md](docs/sac.md#redq)
- **v0.30 package `async`:** actor goroutines with versioned policy snapshots and a learner with V-trace; the policy lag and the throughput are reported. Gate not met with four actors (IQM 467 against 475; one actor reaches 500 on every seed). [docs/async.md](docs/async.md)
- **v0.31 package `tune`:** random search and a tree-structured Parzen estimator over uniform, log-uniform, integer and choice parameters; median pruning; reproducible trials in parallel; JSON results and Go code. Toy gate met (99.5 % of the optimum in 100 trials). A SAC configuration tuned on the pendulum beats the default after 4,000 steps on every confirmation seed (median −156.7 against −263.4). [docs/tune.md](docs/tune.md)
- **v0.32 bandits with action features:** `bandit.SharedLinUCB` and `bandit.NeuralLinear` (neural-linear form; NeuralUCB proper needs per-sample weight gradients that gopher-learn does not give), `bandit.Flatten`, `FeaturePolicy` and `SharedRewardModel` for logs and the estimators of `ope`. Both gates met. [docs/bandits.md](docs/bandits.md#actions-described-by-features)
- **v0.33 `bandit.Interval`:** a bandit over an interval with an adaptive partition, with the probability and the density of every choice. Gate met: regret 0.07 of a fixed grid's. [docs/bandits.md](docs/bandits.md#actions-in-an-interval)
- **v0.35 `recurrent.TrainDQN`:** recurrent DQN with sequence replay, burn-in, double-Q targets and value rescaling. Gate met: nine of ten seeds answer every cue at delay 30; feed-forward DQN stays at chance. [docs/temporal.md](docs/temporal.md#recurrent-dqn)
- **v0.36 package `rnd` and `envs.SparseGrid`:** random network distillation as an environment wrapper for any learner. Gate partly met: with the bonus eight of ten seeds find the goal of the 20 × 20 sparse grid, without it four; the clause that the bonus is shown to help is not met (lower end 0.50). [docs/exploration.md](docs/exploration.md#random-network-distillation-rnd)
- **v0.37 `pg.Config.GSDE`:** state-dependent exploration for PPO and A2C with learned log deviations, `Result.SDELogStd` and checkpoint support. Gate met: gradients agree with finite differences; IQM −173 on the scaled pendulum; the default Gaussian is better (−159), reported. [docs/exploration.md](docs/exploration.md#state-dependent-exploration-gsde)
- **Read tests of the stored formats** (`internal/formattest`): checkpoints of `pg`, `dqn`, `sac` and `td3`, saved bandit learners and agents, observation statistics, transition logs and networks are read from files stored in `testdata/formats` and checked against stored outputs. [docs/checkpoints.md](docs/checkpoints.md#stored-formats)
- **`internal/gate.Improvement`**, the probability of improvement with its bootstrap interval, for comparison gates.
- **API review** of every exported name with proposals for the last 0.x version: [docs/api-review.md](docs/api-review.md).

### Changed
- **Gates of the main learners under method 2** (ten confirmation seeds, IQM and a share of 70 %), declared before their run: PPO, A2C, TRPO (cart-pole and scaled pendulum), DQN, DQN with `KeepBest`, branching DQN, SAC, CrossQ, TD3, DDPG, ARS, GAIL, HER and the observation offset. All main learners meet them (DQN at the margin; with `KeepBest` every seed reaches 500); not met are ARS on cart-pole (IQM 418 against 475), GAIL (IQM −66.4 against −50) and CrossQ against SAC (0.74 [0.48, 0.95]). Results are in [docs/gates.md](docs/gates.md). The method-1 versions of these gates are kept there.
- The method-2 gates recorded before (Rainbow, its comparison, constrained PPO and SAC, multi-discrete PPO) were run again and gave the same results.

## Gates, version 2 of the method

### Added
- **Package `internal/gate`:** confirmation seeds 101 to 110 (and 111 to 120 for a gate's next version), a pass rule on the interquartile mean with its bootstrap interval and a share of 70 % of the seeds, a report with every seed's score, and `Record`, a wrapper that records the return and the cost of every episode without changing the run. The method and every gate result, met or not, are in [docs/gates.md](docs/gates.md).
- **Reproducibility across platforms** is documented: runs repeat bit for bit on the same platform; across architectures fused multiply-add may change the last bits. The module builds for linux amd64, arm64, 386 and arm, windows, js/wasm and without cgo. [docs/environments.md](docs/environments.md#reproducibility-across-platforms).
- **Examples** `examples/constraints` (PPO with and without a limit on a cost) and `examples/structured` (branching DQN and PPO on a multi-discrete action), with expected outputs in gopher-reward-data.
- **Pictures** of the agent loop, the gate method, the encoding of structured spaces and observation normalization in [README.md](README.md#how-it-works-in-pictures).

### Changed
- **Constrained gates redesigned** (see [docs/gates.md](docs/gates.md#why-the-constrained-gates-changed)). The PPO gate moved from the pendulum, which PPO does not learn without scaling, to cart-pole with a cost for the distance from the centre. The SAC gate moved from a speed cost, which a swing-up cannot lower without giving up the task, to a cost for the torque. Both limits bind: the unconstrained policies exceed them.
- **Gate results:** PPO constrained v3 is met (cost IQM 4.1 against the limit 10, normalized return 1.0, ten of ten seeds); v2 kept its cost and missed its return clause on training episodes (IQM 0.78 of 0.8). SAC constrained v2 is met (cost IQM 39.2 against the limit 40 that the unconstrained runs exceed with IQM 77.4, normalized return 1.0). The Rainbow gate v2 is met at the margin (IQM 457 against 400, exactly 70 % of the seeds), and so is its comparison (IQM at least 0.9 times the best single improvement, prioritized replay with 493.9). The multi-discrete PPO gate is met (IQM 10 of 10).
- **Coverage:** every package except the examples is at 95 % or more of its statements; new short tests cover the training paths of `td3`, `recurrent`, `internal/usecase`, `dqn`, `sac`, `envs`, `internal/datagen` and the command.
- **Error messages** of `export`, `agent`, `bandit`, the command and the use cases name the fix, as in the other packages; impossible errors of constant spaces in `envs` are no longer returned.

### Fixed
- A test of `internal/usecase` did not compile for 32-bit platforms (a constant that overflows `int`).
- The CI ran every test without `-short`, which would train every gate; it now runs the short tests, and the new workflow `Gates` runs a gate by hand.

### Dependencies
- `go.mod` requires the tagged gopher-learn v0.15.0 instead of a pseudo-version of a master commit. The packages gopher-reward uses (`nn`, `drift`, `onnx`, `persist`) give the same results: every short test passes and all 22 examples print their stored output.

## v0.34.0 Metrics

### Added
- **Package `metrics`:** counters, gauges and histograms in a registry, written in the text exposition format by `Registry.Write` and served by `Registry.Handler`; names and help texts are validated. `NewCounterFunc` and `NewGaugeFunc` read a value that another type keeps when the registry is written. No dependencies. Guide: [docs/metrics.md](docs/metrics.md).
- **`agent.Stats` and `agent.RegisterMetrics`:** the agent counts decisions, rewards, expired decisions, drifts, accepted and rejected swaps and rollbacks, and reports pending decisions and the policy version; `RegisterMetrics` exports them under a prefix (default `gopher_reward_agent`).

### Known limits
- No labels; the counts of `agent.Stats` start at zero when an agent is loaded.

## v0.27.0 Rainbow as one configuration

### Added
- **`dqn.Rainbow()`:** double, dueling, three-step returns, noisy layers, prioritized replay and 51 quantiles in one configuration. Guide: [docs/dqn.md](docs/dqn.md#rainbow).

## v0.26.0 Structured spaces (learners)

### Added
- **`dqn.TrainBranching` and `dqn.ResumeBranching`:** branching DQN for multi-discrete actions, one block of outputs per dimension, with checkpoints (`dqn.BranchCheckpoint`, `Config.OnBranchCheckpoint`) that resume bit for bit. Guide: [docs/branching.md](docs/branching.md).
- **PPO, A2C and TRPO on multi-discrete actions:** one softmax per dimension; the log-probability, the entropy and the KL divergence are sums over the dimensions. `pg.MultiGreedy` acts greedily. Checkpoints record the sizes. Gate on the dials environment met (IQM 10 of 10 on seeds 101 to 110). Guide: [docs/policy-gradients.md](docs/policy-gradients.md#multi-discrete-actions).
- **`envs.Dials`:** a multi-discrete test environment with a known best action.

### Known limits
- Action masks are not supported together with multi-discrete actions in `pg`.

## v0.25.0 Constrained reinforcement learning (SAC and the PID controller)

### Added
- **`sac.Config.Constraint`:** Lagrangian SAC with a cost critic; the actor follows `(dQ − λ·dQc) / (1 + λ)`. The constraint state is in checkpoints.
- **PID Lagrange multiplier** for `pg` and `sac`: `KP`, `KD` and `Smoothing` next to the learning rate (the integral gain); with `KP` and `KD` at zero it is the plain dual ascent of before.
- **`env.WithActionCost`:** a cost that depends on the action and the observation reached.

### Known limits
- A2C and TRPO do not support a constraint; quantile critics and CrossQ are refused with one.

## v0.26.0 Structured spaces (part: spaces)

### Added
- **`space.MultiDiscrete`, `space.MultiBinary`:** a value per dimension (integers in range, or flags), with one-hot encoding per dimension.
- **`space.Dict`, `space.Tuple`:** named or ordered parts, concatenated in the order given; nested parts allowed. Guide: [docs/spaces.md](docs/spaces.md).

### Known limits
- Algorithms do not train on multi-discrete actions yet (PPO and branching DQN are open within v0.26); `pg.Train` rejects them.
- The `space.Space` interface did not change, so the change is not breaking.

## v0.25.0 Constrained reinforcement learning (PPO)

### Added
- **`env.WithCost` and `env.CostReporter`:** a cost per step next to the reward; snapshots delegate to the wrapped environment.
- **`pg.Constraint`:** Lagrangian PPO. A second critic predicts the cost, the policy is trained on `(A_reward − λ·A_cost) / (1 + λ)`, and the multiplier moves by dual ascent towards the limit. `Iteration.Cost` and `Iteration.Lambda` report it; the multiplier is in checkpoints. Guide: [docs/constraints.md](docs/constraints.md).

### Known limits
- Only PPO supports a constraint. Soft actor-critic (`sac`) is open.
- Gate result: the cost clause holds on seeds 1 to 3 (12 to 27 against a limit of 40). The return clause does not: the constrained return is 17 to 33 % below the unconstrained one. The gate is kept as written and reported as not met.

## v0.24.0 Checkpoints and resume (dqn, sac, td3)

### Added
- **`dqn.Resume`, `sac.Resume`, `td3.Resume`** with `Config.CheckpointEvery` and `Config.OnCheckpoint`: a run resumes bit for bit from any of its checkpoints. The replay log is saved (`transition.Log.State` and `transition.RestoreLog`), with the priority tree of prioritized replay, the n-step window, the temperature, and the random sources. Guide: [docs/checkpoints.md](docs/checkpoints.md).
- **`envs.Pendulum` snapshot** (`Snapshot`, `Restore`), so that the pendulum can be resumed mid-episode.

### Known limits
- Coverage of `sac` (93 %), `dqn` (93 %) and `td3` (83 %) is below the 95 % target; the gaps are older code paths.

## v0.24.0 Checkpoints and resume (pg)

### Added
- **`pg.Checkpoint`, `pg.Resume`, `pg.ReadCheckpoint`:** `pg.Config.CheckpointEvery` with `OnCheckpoint` writes a checkpoint every N updates; `Resume` continues a run from one. A checkpoint holds the networks, the optimizers, the random sources, the counters, the returns and, for an environment with a snapshot, the episode in progress. Guide: [docs/checkpoints.md](docs/checkpoints.md).
- **`env.Snapshotter`:** the optional interface for saving an environment's state; the cart-pole and `env.TimeLimit` (over a snapshotting environment) implement it.

### Known limits
- Only `pg` (PPO, A2C, TRPO) supports checkpoints. `dqn`, `sac` and `td3` follow when their replay logs can be saved.
- Without an environment snapshot a resume starts a new episode.

## v0.23.0 Observation normalization

### Added
- **`env.NormalizeObs`:** a wrapper that centres, scales and clips observations with running statistics (`env.ObsStats`, Welford's update, exact merge of parallel statistics), with a frozen mode for serving and a versioned, validated save and load. Guide: [docs/normalization.md](docs/normalization.md).

### Known limits
- The first clause of the normalization gate is not met: PPO solves cart-pole scaled by 1000 without normalization on seeds 1 and 2 and reaches 495.1 on seed 3. The second clause (with normalization equal to the unscaled run) is met.

## v0.22.0 Sequential off-policy evaluation

### Added
- **Episode estimators in `ope`:** `PDIS`, `SelfNormalized`, `SequentialDR`, `DirectMethod` and `FQE` (fitted Q evaluation with `nn`), with `Episodes` to split a log at `Done`. Gate on a tabular chain with a known value over 50 logs: differences of at most 0.02 for the estimators, FQE within 0.1 %. Guide: [docs/ope.md](docs/ope.md#sequential-estimates).

## v0.21.0 Evaluation across seeds

### Added
- **Package `stats`:** the interquartile mean, stratified bootstrap intervals, performance profiles with bands, the probability of improvement and the optimality gap for score matrices of tasks by runs. No dependencies. Guide: [docs/stats.md](docs/stats.md).

## Release candidate of the documentation (v0.20)

### Added
- **`sac.Config.Beta1`:** the Adam first moment; the CrossQ paper uses 0.5. With 0.5 and 256 units CrossQ is faster than SAC on the pendulum (gate on fresh seeds 81 to 86).
- **`dqn.Config.Relabel`:** the hindsight hook for the discrete learner, with `NSteps` 1. **`envs.NewGridGoal(n)`:** a discrete goal environment on a grid. The DQN gate on the grid is met on fresh seeds 51 to 53.
- **`pg.Config.NormalizeValues`:** the critic is trained on returns normalized per rollout. Off by default; it helps TRPO on the unscaled pendulum (mean −260 to −172 on the tuning seeds) and makes GAIL worse.
- **Gate for SAC with the HER hook** on the point goal (seeds 41 to 43, the TD3 configuration): 1.00 with the hook, 0.01 to 0.07 without.
- **Examples** `examples/td3`, `examples/offline`, `examples/masks` and `examples/export`, with expected outputs in gopher-reward-data.

### Changed
- **Configuration messages** of `ope`, `agent`, `bandit`, `offline`, `space`, `env`, `reward`, `recurrent`, `transition`, `dqn`, `envs`, `mask` and `sumtree` name the fix, as those of `sac`, `td3`, `pg`, `ars`, `gail`, `her` and `eval` do.

### Known limits
- **TRPO on the unscaled pendulum:** not reliable: on fresh seeds 71 to 75 three miss −200. The gate keeps the scaled setting.
- **CrossQ (v0.16):** the pendulum gate is met for the paper's setting only (β₁ 0.5, 256 units); on the mountain car it is equal to SAC, not faster. The default CrossQ is slower. TQC is not faster.
- **GAIL (v0.18):** seed 15 of the tuning seeds still fails under every setting tried, including normalized returns and 300,000 policy steps.

## Completion of v0.16 to v0.19

### Added
- **Online HER:** `td3.Config.Relabel` and `sac.Config.Relabel` are called at the end of every episode with its transitions; the transitions they return go into the replay buffer. `her.Hook` builds the function for the point goal. On the gate seeds 41 to 43 TD3 with the hook reaches 0.95 to 1.00 success, without it 0.00 to 0.01.
- **`ars.Config.Rollouts`:** episodes per candidate, from start states shared by the plus and minus candidates. **`ars.Config.MinSpread`:** a floor on the spread of the top returns, which keeps the step bounded when the search has converged.
- **Allocation budgets** for TRPO, ARS, GAIL and the HER hook, in `pg`, `ars`, `gail` and `her`. The table is in [docs/performance.md](docs/performance.md#budgets-of-v017-to-v019).
- **Examples** `examples/ars`, `examples/her` and `examples/gail`, with expected outputs in gopher-reward-data.

### Changed
- **ARS pendulum gate:** the pendulum setting is 12,000 iterations, 8 rollouts, step 0.05, noise 0.2, a spread floor of 30 and 8 hidden neurons. It passes on the fresh seeds 61 to 65 (−124 to −180). Earlier gate seeds failed, and [docs/ars.md](docs/ars.md) records each failure and its diagnosis.
- **Gates fail instead of skipping:** the ARS and GAIL gates now fail when a seed misses its threshold. Before, they logged and skipped.
- **Clearer configuration errors:** the checks of `sac`, `td3`, `pg`, `dqn`, `ars`, `gail`, `her` and `eval` name the field and the value that fixes them.

### Known limits
- **TQC and CrossQ (v0.16):** the gate is not met. Neither variant reaches the return of SAC in fewer steps, at one or at four updates per step. The numbers are in [docs/sac.md](docs/sac.md#more-updates-per-step-tuning-seeds-11-to-16).
- **GAIL (v0.18):** seed 15 of the tuning seeds fails under every setting tried. The gate on seeds 1 to 3 passes.
- **HER (v0.19):** the sac hook is tested for its mechanics but not measured; dqn has no hook.

## Goal-conditioned learning (HER)

### Added
- **`envs.GoalEnv` and `envs.PointGoal`:** an environment whose observation holds a state and a desired goal, with the achieved goal, the goal replacement and a reward that can be recomputed for any goal. The point environment moves in [−1, 1]² and has a sparse reward (0 within 0.05 of the goal, −1 elsewhere).
- **`her` package:** `her.Collect` records episodes, `her.Relabel` adds future-goal copies with recomputed rewards, `her.Success` measures the fraction of episodes that end on the goal. Guide: [docs/her.md](docs/her.md).
- Gate: TD3 trained offline on relabelled episodes reaches a success rate of 1.00 on seeds 1 to 3; without relabelling it reaches 0.00 to 0.02.

### Known limits
- HER runs on stored episodes and an offline learner. The `td3`, `sac` and `dqn` learners create their replay buffers internally and do not accept transitions from outside, so HER in their online loop is not built.
- The goal tolerance was tightened from 0.1 to 0.05 after tuning, because at 0.1 the baseline without HER already succeeded.

## GAIL

### Added
- **`gail` package:** generative adversarial imitation learning. `gail.Collect` records an expert's state-action pairs; `gail.Train` runs `pg.Train` on the environment with the discriminator's reward −log(1 − D(s, a)) and updates the discriminator after every rollout. (The guide was removed with the package in v0.39.)
- Gate: on the pendulum, a TRPO imitator reaches the expert's return within 50 on seeds 1 to 3 (differences +7, −35 and −18).

### Known limits
- GAIL is unstable across seeds. Over the tuning seeds the discriminator size and learning rate decide whether the policy learns; the chosen 16-neuron discriminator was the most robust of those tried, not a universal setting.
- Discrete actions are not encoded: the demonstrations need one number per action dimension.

## TRPO and ARS

### Added
- **`pg.TRPO` and `pg.Config.MaxKL`:** trust-region policy optimization. One natural-gradient step per rollout, limited by the mean KL divergence (default 0.01) and a backtracking line search. The surrogate, the KL and the conjugate gradient are checked against finite differences.
- **`ars` package:** augmented random search for small deterministic policies. Parallel over an environment pool, reproducible across worker counts, with normalized observations. Guide: [docs/ars.md](docs/ars.md).
- Gates: TRPO solves cart-pole (500 on seeds 1 to 3) and the pendulum with reward scaling by 0.1 (−159 to −175 on seeds 1 to 3); the KL of every accepted step stays within the limit.

### Known limits
- **ARS on the pendulum:** the gate is not met. Seeds 1 and 2 reach −161 and −197; seed 3 reaches −243 (threshold −200). The gate test logs the numbers and skips with the failing seeds. The likely cause, not yet tested, is that all candidates of an iteration share one start state and each return is one episode; the analysis and the next experiments are in [docs/ars.md](docs/ars.md#how-the-pendulum-gate-was-reached).
- **TRPO on the pendulum:** it needs the reward scaling. Without it, the same seeds reach −257, −222 and −161 at 200,000 steps. On seeds 4 to 6 the scaled setting reaches −169, −173 and −207.

## Test coverage and error handling

### Changed
- **Training divergence is an error, not a panic.** When a gradient or a loss is not finite, `sac`, `td3` and `offline` return an error that wraps `nn.ErrNonFinite`, and the message names the stage that failed. Before, the classic, ensemble and discrete SAC learners and TD3 panicked on it.
- **`internal/must`:** errors that the algorithms' own shapes or constants make impossible panic with an internal-invariant message. Errors caused by the caller stay errors.
- **`usecase`:** `Discounted` rejects fewer than one episode or horizon step, and `RunPricingTuned` rejects fewer than one round. Before, zero episodes returned NaN.
- **`mask.Random`** is rewritten without an unreachable fallback; the choice it makes is the same.
- **`ope`:** the branches that never run, for a zero denominator and for a zero effective sample size, are removed. The weights are non-negative, so the denominator is never zero there.

### Fixed
- `examplesets` and the agent test ignored errors of their output and of the retraining callback; both are checked now.

### Tests
- Every package other than the examples is at 95 % statement coverage or more (total 96.6 %). The lowest are the transition and rollout packages at 95.2 %, and the environments at 95.1 %.
- Tests for divergence (`sac`, `td3`, `offline`), zero-width layers, cancellation inside each loop, failing files and writers, and the gates behind every error return.
- Two `offline` branches stay uncovered: the divergence in the IQL policy and in the continuous IQL actor. No learning rate reaches them before the value networks fail.

## TQC and CrossQ

### Added
- **`sac.Config.Quantiles`, `Critics`, `Drop` (TQC):** truncated quantile critics. Each critic outputs quantiles, the target pools and truncates them, and the policy follows the mean over all quantiles.
- **`sac.Config.CrossQ`:** SAC without target networks. The critics use layer normalization, not the batch normalization of the paper (gopher-learn has no batch normalization).
- Tests for the quantile loss (against finite differences), the configuration rules, and the reproducibility of TQC and CrossQ runs.

### Known limits
- On the pendulum at 25,000 steps, TQC and CrossQ are not measurably faster than SAC over three seeds. On the mountain car no variant is solved at 50,000 steps. The v0.16 gate is not met; see [docs/sac.md](docs/sac.md#variants-tqc-and-crossq).

## Performance

### Added
- Benchmarks (`bench_test.go`) for the environment steps, the replay log, the sum tree and the training of every algorithm.
- Allocation budgets (`budget_test.go`) for DQN, TD3, SAC, PPO and recurrent PPO, and for an environment step. The counts are taken on one processor (`internal/budget`).
- **`transition.Log.SampleInto`:** samples into a batch that the caller reuses; it allocates nothing once the batch is large enough.
- `docs/performance.md`: the measurements, the profile findings, and what is not done yet.

### Changed
- Training allocates far less: per environment step, DQN 273 → 70, SAC 2,070 → 530, TD3 1,043 → 400, PPO 47 → 33, recurrent PPO 88 → 33 (all processors). The seeded results are bit for bit unchanged.
- SAC, discrete SAC, TD3, DQN and PPO evaluate the networks of a batch through `internal/infer`, which keeps one predictor per network, and SAC and TD3 reuse their update buffers.
- The GRU and LSTM keep the gates of an episode in one buffer and reuse their backward-pass vectors.

## ONNX export of recurrent layers

### Added
- **`export.SaveGRU`, `export.SaveLSTM`, `export.GRU`, `export.LSTM`:** write the GRU and the LSTM as ONNX, with their states as inputs and outputs. The GRU and the LSTM gates are converted to the ONNX conventions.
- **`export.LoadGRU`, `export.ReadGRU`, `export.LoadLSTM`, `export.ReadLSTM`:** read them back; the round trip reproduces the steps to float32 precision.
- The ONNX Runtime check: the models in `gopher-reward-data/export/recurrent` run in ONNX Runtime 1.19 with a largest difference of about 1e-7 (`verify_onnxruntime.py`).

## Action masks

### Added
- **`Config.ActionMask`** in `pg` (PPO and A2C), `dqn` (every variant) and the new **`sac.TrainDiscrete`** with `sac.DiscreteConfig.ActionMask`. Masked actions get probability zero, are never played, and are excluded from the targets. Evaluate with `pg.MaskedGreedy`, `dqn.MaskedGreedy` or `sac.GreedyDiscrete`. See [docs/masks.md](docs/masks.md).
- **`sac.TrainDiscrete`:** soft actor-critic for discrete actions, with a learned temperature (target entropy 0.98·log n).
- **`internal/mask`:** the shared mask helpers.

## Offline learning

### Added
- **`offline`:** behaviour cloning for discrete and continuous actions; `TrainDiscrete` with CQL, IQL and BCQ; `TrainContinuousIQL`. Learned from random cart-pole play, CQL reaches 160 and IQL 499 against 21 for behaviour cloning. See [docs/offline.md](docs/offline.md).
- **`td3.TrainOffline`:** TD3+BC (`Config.BehaviourWeight`) and the conservative critic penalty (`Config.ConservativeWeight`) on a pendulum log, without environment steps during learning (−182 and −184 after 20,000 steps).
- **`td3.Config`:** `ConservativeSamples` for the penalty.
- The off-policy check: the doubly robust estimate of a learned policy agrees with its own average reward within 0.03 on a held-out contextual bandit log.

### Changed
- **`td3`:** the online and the offline paths share one updater. The online results are unchanged (TD3 −180.9, DDPG −178.3 after 15,000 steps).

## Continuous control complete

### Added
- **`td3`:** twin delayed deep deterministic policy gradients with target smoothing and delayed policy updates; `Config.DDPG` is the DDPG preset. Tested on the pendulum (TD3 −181, DDPG −178 after 15,000 steps, seed 1). See [docs/td3.md](docs/td3.md).
- **`recurrent`:** PPO with a Gaussian policy for `space.Box` actions on top of the GRU and LSTM cells, with one learned log deviation per action dimension. `recurrent.Evaluate` acts with the clipped mean.
- **`envs.NewDelayedTarget`:** the continuous memory task; the recurrent Gaussian policy answers the cue exactly with delay 5.

## DQN building blocks

### Added
- **`dqn.Config.NSteps`:** n-step returns; with the default of one the stored transitions are the same as before.
- **`dqn.Config.Dueling`:** dueling heads, folded into one network with one output per action.
- **`dqn.Config.Quantiles`:** QR-DQN with the quantile Huber loss; the policy acts on the mean of the quantiles.
- **`dqn.Config.Noisy`** and `NoisySigma`: noisy networks, which replace ε-greedy exploration.
- Every variant learns cart-pole (`TestVariantsLearnCartPole`); the default results and the example output are unchanged (`examplesets -check`).

## Recurrent policies, synthetic data and the ONNX reader

### Added
- **`recurrent`:** GRU and LSTM layers with backpropagation through time over whole episodes, checked against finite differences; a recurrent PPO (`recurrent.Train`, `Config.Cell` = `gru` or `lstm`) that solves `envs.DelayedCue` with delays 5 and 30 (1.000 on 500 episodes).
- **`envs.DelayedCue`:** the memory test. Stacked observations solve it only when the stack covers the delay.
- **`internal/sumtree`**, **`env.Pool`**, **`envs.MountainCar`** and the continuous policy gradients were already in the previous sections; this section adds the data for them.
- **`export`:** `ReadNetwork` and `LoadNetwork`, the ONNX reader for the dense networks the writer produces.
- **Synthetic data sets** for the memory task, the Gaussian log-probabilities, the mountain car, the pool, the sum tree, the recurrent gradients and the ONNX export (`internal/datagen/built.go`, checked in `internal/datatest/built_test.go`).

### Changed
- The `recurrent` training is PPO with clipping and GAE, replacing the single-step actor-critic.
- The data repository's inventory files were regenerated: the generator uses a start stock of 2, the committed files had 10.

## Second continuous environment and parallel environments

### Added
- **`gopher-reward train`:** `-algo ppo` and `-algo a2c` on any built-in environment, `-scale` for the reward, and the mountain car as `-env mountaincar`.
- **`envs.NewMountainCar`:** the continuous mountain car with a sparse goal, tested for its reward, goal, limit and reproducibility.
- **`env.Pool`:** several independent environments stepped in parallel, with per-environment random sources and error reporting. Benchmarks in `envs` show when it pays off.

## Prioritized replay

### Added
- **`dqn.Config.Prioritized`:** prioritized replay with importance weights, `PriorityAlpha` and `PriorityBeta`. Off by default, so the uniform results are unchanged. The sum tree is `internal/sumtree`.

## Continuous policy gradients

### Added
- **`pg`:** PPO and A2C with a Gaussian policy for `space.Box` actions: the network outputs the mean and the log standard deviation, the sampled action is clipped to the bounds, and `pg.Mean` gives the deterministic policy. The losses and gradients are in `pg/head.go` and checked against numerical derivatives. PPO solves the pendulum with the reward scaled by 0.1.
- **`rollout.Step.Vector`:** the sampled action of a continuous policy.

### Changed
- `pg.Train` accepts a `space.Box` as well as a discrete action space.

## Use cases

### Added
- **`internal/usecase`:** five simulators with known truths: pricing (bandits, off-policy judgement), churn (retention offers, randomized and targeted logs), inventory and maintenance (finite MDPs solved exactly by value iteration, `Solve` and `EvaluatePolicy`), and HVAC (a continuous-action room, with its optimum from dynamic programming on a temperature grid).
- **Examples:** `examples/pricing`, `examples/churn`, `examples/inventory`, `examples/maintenance`, `examples/hvac`.
- **gopher-reward-data:** `pricing/`, `churn/`, `inventory/`, `maintenance/`, `hvac/`, each with a README, a log or trajectories and a `truth.json`. Expected outputs of the examples are in `examples/`.
- **Documentation:** [docs/usecases.md](docs/usecases.md) with the measurements over several seeds, the lessons and the limits.

### Fixed in the measurements
- The bandit defaults for the exploration (LinUCB bonus and Thompson scale 0.5) are too small for rewards up to 10. The use case uses 5 for both, chosen on seeds 1 to 5 and checked on seeds 6 to 10.

## DQN robustness

### Added
- **`dqn`:** `KeepBest` returns the best checkpoint of the greedy policy, judged on separate check episodes, instead of the last network. On fresh seeds 61 to 84 on cart-pole it solved 24 of 24 runs, against 16 of 24 without it.
- **`dqn`:** `Result.BestScore` and `Result.BestStep`.

### Documented
- Why cart-pole runs fail: they reach the maximum and then forget it. Single-knob changes (target τ, exploration, buffer, learning rate, batch, discount, learning-rate decay) did not improve the success rate on fresh seeds. See [docs/dqn.md](docs/dqn.md).

## v0.8.0

Interop and tooling, in progress. See [docs/tooling.md](docs/tooling.md).

### Added
- **`cmd/gopher-reward`:** `eval` estimates a saved bandit policy's value offline (IPS, SNIPS, DR) on a CSV log; `serve` runs an agent over HTTP (`/act`, `/reward`, `/status`) with its state loaded and saved from a file; `train` trains DQN on cart-pole or SAC on the pendulum and writes the network.
- **`export`:** ONNX export of networks, a wrapper of gopher-learn's writer.

## v0.7.0

Continuous control, in progress: soft actor-critic. See [docs/sac.md](docs/sac.md).

### Added
- **`sac`:** `Train` learns a squashed Gaussian policy with two critics, target critics, replay, the reparameterized actor gradient and a learned entropy temperature. `Deterministic` acts with the mean.
- **`envs.NewPendulum`:** the swing-up problem with continuous torque and the Gym cost as default reward.

## v0.6.0

Temporal context, in progress: stacked observations. See [docs/temporal.md](docs/temporal.md).

### Added
- **`env.Stack`:** wraps an environment with a Box observation space so that each observation is the last k observations, oldest first. DQN scores 1.000 on a two-step memory task with it and 0.487 without.

## v0.5.0

Agents in production, in progress. See [docs/agents.md](docs/agents.md). Exploration limits are in: `MinProbability` gives every action a floor in the served probabilities. Agents are complete for the roadmap of v0.5.

### Added
- **`agent`:** `Act` serves decisions with event IDs, `Reward` attaches the reward later and updates the live policy, ADWIN drift detection on the rewards, `Retrain` in the background with a SNIPS guardrail on the newest events, versions and `Rollback`, and `Run` for periodic retraining. `Outcome` turns the outcome the application observed into a reward with `Config.Reward`; `Expiry` and `DefaultReward` reward decisions that never get a reward. `MinProbability` floors the served probabilities and the agent draws the action with its own saved random source. `Agent.Save` and `agent.Load` keep the state across restarts; `bandit.Save` and `bandit.Load` store the bandit learners with their random source.

## v0.4.0

Value-based learning: DQN with a replay buffer, a target network and the double estimate. See [docs/dqn.md](docs/dqn.md). Not yet robust: cart-pole is solved for about half of the 16 seeds tested.

### Added
- **`dqn`:** `Train` learns the Q-values of a discrete-action environment with ε-greedy exploration, a replay buffer (`transition.Log`), a target network (hard copy or soft update), the Huber loss on the taken action's Q-value and optionally the double estimate of the target (`Targets`). Gradients come from gopher-learn (`TrainBatchGradient`). `dqn.Greedy` gives the evaluation policy.

## v0.3.0

Policy gradients: A2C and PPO for discrete actions. See [docs/policy-gradients.md](docs/policy-gradients.md).

### Added
- **`rollout`:** the rollout buffer with generalized advantage estimation (GAE), where an episode cut by a time limit is bootstrapped and only a termination ends the value; advantage normalization; non-finite values are rejected.
- **`pg`:** `Train` runs `PPO` (clipped objective, several epochs of minibatches, early stop at a target approximate KL) or `A2C` on an environment with a discrete action space. Policy and critic are gopher-learn networks: the policy is trained with the gradient at its softmax logits (`nn.Network.TrainBatchGradient`), the critic with the squared error to the returns. Config options cover the discount, GAE, learning rate, epochs, minibatches, clipping, entropy bonus with an optional linear schedule and gradient clipping; a run is reproducible from its seed.
- **`pg.Greedy`:** the greedy policy of a trained actor, for evaluation with `eval.Run`.
- **Example [policy-gradient](examples/policy-gradient):** PPO and A2C on cart-pole with the greedy evaluation.
- **Dependency:** [gopher-learn](https://github.com/breskos/gopher-learn) at master (2b212ea), for the gradient training of networks.

## v0.2.0

Contextual bandits and off-policy evaluation. See [docs/bandits.md](docs/bandits.md) and [docs/ope.md](docs/ope.md).

### Added
- **`bandit`:** three learners with one ridge model per action, updated one record at a time: `EpsilonGreedy` (closed-form probabilities), `LinUCB` (upper confidence bound, deterministic) and `Thompson` (posterior sampling; exact probabilities by one-dimensional quadrature, deterministic and never zero). Every choice reports its probability; `Probabilities` gives the whole distribution.
- **`ope`:** off-policy evaluation of a target policy on a transition log: `IPS`, `SNIPS` and `DR` with 95 % bootstrap intervals, the effective sample size, weight clipping through `Options.MaxWeight`, and `FitRewardModel` for the reward model of DR. Invalid records are named in the error, and a target without overlap is an error.
- **`internal/linalg`:** ridge regression with Sherman-Morrison updates.
- **Example [bandit-ope](examples/bandit-ope):** three learners on a contextual bandit, then a policy judged on a log of another without running it.

## v0.1.0

Environments, rewards and transitions. See the [roadmap](ROADMAP.md#v010--environments-rewards-and-transitions).

### Added
- **`space`:** `Discrete(n)` and `Box(low, high)` spaces with `Dim`, `Width`, `Contains`, `Sample(rng)` and `Encode` (one-hot for discrete values). See [docs/environments.md](docs/environments.md).
- **`env`:** the `Env` interface with `Reset(rng)` and `Step(action)`, returning observation, reward, `Terminated` and `Truncated`; the wrappers `TimeLimit`, `ScaleObservation` and `ScaleReward`.
- **`envs`:** seeded test environments whose best policy is known: cart-pole (500 steps, balanced by a simple policy), a multi-armed bandit, a drifting bandit whose best arm changes at a known step, a contextual bandit with a linear reward and a chain with a delayed reward. Each takes a `reward.Reward`.
- **`reward`:** the `Reward` interface with `Context` and `Func`; a weighted `Sum` of named terms with `Breakdown`; penalties `NewLimit` and `NewForbid`; `NewClip`; a running `Normalizer`; potential-based `NewShaping`. See [docs/rewards.md](docs/rewards.md).
- **`transition`:** the `Transition` type with the probability of its action, and a `Log` that is safe for concurrent use, keeps the most recent transitions in bounded memory and samples batches. `Encode`, `Decode`, `Save` and `Load` store it as versioned JSON that is validated when read, with a fuzz test. See [docs/transitions.md](docs/transitions.md).
- **`eval`:** `Run` plays a `Policy` for episodes with return, length and running mean, records the steps in a `transition.Log` and stops on context cancellation; `Prequential` tracks the reward of a stream. See [docs/evaluation.md](docs/evaluation.md).
- **Examples:** [cartpole](examples/cartpole) and [reward-shaping](examples/reward-shaping), both without data files.
- **Project:** module `github.com/breskos/gopher-reward`, package documentation, roadmap, contribution and release guides, CI (tests with the race detector and coverage on Go 1.24 and the latest Go, golangci-lint, 32-bit tests and builds without cgo for ARM, RISC-V and WebAssembly), issue and pull request templates, Dependabot.

[1.0.0]: https://github.com/breskos/gopher-reward/releases/tag/v1.0.0
