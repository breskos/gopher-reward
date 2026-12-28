# Roadmap

> **Reinforcement learning in pure Go for agents that keep learning safely inside a Go service — no cgo, no GPU.**

gopher-reward is not a general deep-learning library and not a training cluster. It focuses on agents that run inside a service: they act on states as they come in, receive rewards that may arrive much later, notice when the world changes, and put a new policy live only after it was checked on the data the old one collected. Every feature below is judged against that focus. The [README](README.md) says who the library is for; ideas that are not planned yet are collected in [IDEAS.md](IDEAS.md).

The networks, drift detection, evaluation and the persistence of networks come from [gopher-learn](https://github.com/breskos/gopher-learn); gopher-reward adds what is specific to reinforcement learning and does not copy code from it.

Every version comes with quality tests on the environments of v0.1.0, whose best policy is known, and with a runnable example.

Since v1.0.0 (released 2026-12-28) the API is stable: minor and patch versions do not break it, and the formats v1.0.0 writes stay readable by every 1.x version. The versions before it were never tagged; the [changelog](CHANGELOG.md) lists every breaking change among them with migration notes.

## Status: what works today, and what does not yet

By area, with the version that built it. The versions themselves, their goals and their gates follow in the overview and the sections below.

| Area | Works | Not yet, or with a known limit | Guide |
| --- | --- | --- | --- |
| Main learners on ten seeds (method 2) | PPO, A2C, TRPO, DQN, SAC, TD3, DDPG, HER and ARS meet their gates on ten seeds used once; DQN at the margin (seven of ten; more steps make it forget more), every seed with `KeepBest`; TRPO also on the unscaled pendulum (v0.41, 400,000 steps, every seed); ARS on cart-pole after a bug fix, in version 3 on fresh seeds | CrossQ is faster than SAC in environment steps with batch normalization (every seed, v0.41), not with layer normalization; an update of CrossQ costs about 13 times one of SAC | [gates](docs/gates.md), [CrossQ](docs/sac.md#crossq-with-batch-normalization) |
| Agents in production: decisions per request, delayed rewards, drift, guarded policy swap, metrics | Yes (v0.1 to v0.19, metrics in v0.34) | The agent's counts are saved with it since v0.39; older states start at zero | [agents](docs/agents.md) |
| Judging an algorithm on several seeds (v0.21) | Interquartile mean, stratified bootstrap intervals, performance profiles, probability of improvement | Plots are not included | [stats](docs/stats.md) |
| Off-policy evaluation (v0.22) | Importance sampling, self-normalized, sequential doubly robust, fitted Q evaluation; the chain gate is met | Confidence intervals for the sequential estimators are bootstrap intervals over episodes | [ope](docs/ope.md) |
| Observation normalization (v0.23) | Running statistics saved with the policy, frozen for serving | Equal scales alone do not need it (PPO solves cart-pole scaled by 1000 without it); the gates with unequal scales and with shifted inputs are met | [normalization](docs/normalization.md) |
| Checkpoints and resume (v0.24) | PPO, A2C, TRPO, DQN (all variants, branching too), SAC, TD3, ARS, the offline learners and the recurrent PPO and DQN resume bit for bit on the same platform; the replay log, the networks, the optimizers and the random sources are saved | Without an environment snapshot a resume starts a new episode; `async` and the intrinsic head of `pg` have no checkpoints | [checkpoints](docs/checkpoints.md) |
| Constrained learning (v0.25) | PPO, A2C, TRPO and SAC with a cost per step, a limit, and a PID-controlled Lagrange multiplier; costs of the action; several costs with a limit each (v0.40). Gates with binding limits met: PPO keeps 4.1 against a limit of 10 (43.5 without), SAC 39.2 against 40 (77.4 without), both without losing return | PPO during training, with its stochastic policy, loses return near the limit (gate v2, return clause not met; with more budget the limit stops binding, accepted); the gates are for one cost, PPO and SAC; A2C, TRPO and several costs are tested for correctness only | [constraints](docs/constraints.md) |
| Structured spaces (v0.26) | `MultiDiscrete`, `MultiBinary`, `Dict`, `Tuple` with one-hot encoding; branching DQN and PPO, A2C and TRPO on multi-discrete actions (gates met), with action masks (v0.39) | The other learners refuse multi-discrete actions | [spaces](docs/spaces.md), [branching](docs/branching.md) |
| Rainbow preset (v0.27) | `dqn.Rainbow()`: double, dueling, n-step, noisy, prioritized, quantile networks; `dqn.RainbowCategorical` with the categorical distribution (C51, v0.40), gate met on every seed (IQM 500) | The quantile preset's gate is met at the margin (IQM 457 against 400, 7 of 10 seeds; more budget does not help, accepted); prioritized replay alone is as good on cart-pole; measured on cart-pole only | [dqn](docs/dqn.md) |
| Metrics (v0.34) | Counters, gauges, histograms, function-backed instruments, registry, `/metrics` handler in the exposition format; the agent exports its counts (`agent.RegisterMetrics`); labelled counters and gauges and the gauges of a training loop (v0.39) | No labels on histograms; training loops report through `Config.Progress`, which `metrics.Training` reads | [metrics](docs/metrics.md) |
| MARWIL (v0.28) | Advantage-weighted cloning from logs; 6.8 times the return of behaviour cloning on random cart-pole logs | | [offline](docs/offline.md#advantage-weighted-cloning-marwil) |
| REDQ (v0.29) | An ensemble of critics with targets from random subsets; reaches −200 on the pendulum in a median of 3,100 steps against 5,200 for SAC, faster on every seed | About 25 times the critic work per step; pays off when environment steps are expensive | [sac](docs/sac.md#redq) |
| Asynchronous actors with V-trace (v0.30) | Actors and a learner on goroutines, discrete and box actions; lag and throughput reported | Gate version 2 met: with slow steps four actors run 4.05 times the steps of one and learn as well; on cheap environments the learner is the bottleneck and it is not faster than `pg`; not reproducible run to run; box actions (v0.40) have no gate and do not learn the pendulum | [async](docs/async.md) |
| Hyperparameter search (v0.31) | Random search and TPE, median pruning, JSON, Go code; 99.5 % of a toy optimum in 100 trials | Tuned configurations with gates met: SAC on the pendulum (every seed), DQN with hindsight on the grid goal (every seed), DQN on cart-pole at 20,000 steps (IQM 466 against 142, one seed below the default) | [tune](docs/tune.md) |
| Bandits with features and over intervals (v0.32, v0.33, v0.41) | Shared LinUCB, a neural-linear model, NeuralUCB with the bound on the gradient of all weights, an adaptive partition of an interval; all gates met | Over all rounds of the bump task NeuralUCB earns less than the neural-linear model (0.80 to 0.95 of the oracle against 0.96 to 0.97) | [bandits](docs/bandits.md#actions-described-by-features) |
| Recurrent DQN (v0.35) | Sequence replay with burn-in and value rescaling; answers the delayed cue at delay 30 on nine of ten seeds; windows from the stored recurrent state (v0.40, experimental) | No claim for the stored state: at delay 100 it stays at chance with and without it | [temporal](docs/temporal.md#recurrent-dqn) |
| Exploration: RND and gSDE (v0.36, v0.37) | A novelty bonus for any learner; state-dependent noise for PPO and A2C | RND with `DecaySteps`: gate version 2 met at the margin (7 of 10 seeds reach the goal, the bonus finds it sooner; more budget does not help, accepted); the intrinsic value head (v0.39) is experimental and not better on the development seeds; gSDE meets −200 on the pendulum but is not better than the default | [exploration](docs/exploration.md) |
| Stable API (v1.0.0) | Not yet | The versions up to v0.41 are built, with the API review's proposals in (v0.38, [migration](CHANGELOG.md)); v1.0 builds on gopher-learn v0.21.0 and waits for a release | [v1.0.0](#v100--stable-api) |

Every row with a gate reports the gate result, met or not, in its guide, in the version sections below and in [docs/gates.md](docs/gates.md). Gates are judged on ten seeds that are used once, against thresholds written down before the run; a gate is not changed to fit a result.

## Overview

| Version | Theme | Status |
| --- | --- | --- |
| v0.1.0 | Environments, rewards and transitions | done |
| v0.2.0 | Contextual bandits and off-policy evaluation | done |
| v0.3.0 | Policy gradients: actor-critic and PPO | done |
| v0.4.0 | Value-based learning: DQN with a replay buffer | done |
| v0.5.0 | Agents in production | done |
| v0.6.0 | Temporal context: stacked states and recurrent policies | done (recurrent PPO with GRU and LSTM solves delays 5 and 30) |
| v0.7.0 | Continuous control: SAC | done |
| v0.8.0 | Interop and tooling | done (ONNX reader and writer for dense networks) |
| v0.9.0 | Developer experience | done: examples for every algorithm and the masks, export and offline learning; guides; error messages that name the fix in every package |
| v0.10.0 | DQN building blocks: dueling, n-step, noisy nets, distributional QR-DQN | done (cart-pole: noisy 500, n-step 499, dueling 425, quantiles 174 after 40,000 steps) |
| v0.11.0 | Continuous control complete: TD3 (with DDPG as a preset), recurrent PPO for continuous actions | done (pendulum: TD3 −181, DDPG −178; recurrent PPO answers the cue exactly) |
| v0.12.0 | Offline learning: behaviour cloning, CQL, IQL, BCQ, TD3+BC, continuous IQL | done |
| v0.13.0 | Action masks for PPO, DQN and discrete SAC | done |
| v0.14.0 | Export complete: recurrent layers in ONNX | done (GRU and LSTM round trip, checked by ONNX Runtime 1.19) |
| v0.15.0 | Performance: benchmarks, allocation budget, profiles | done (allocations per step down 62–74 % for SAC, TD3, DQN; the comparison with other frameworks is kept outside the repository) |
| v0.16.0 | Sample-efficient SAC variants: TQC and CrossQ | partly met: CrossQ with Adam β₁ 0.5 and 256 units is faster than SAC on the pendulum (fresh seeds, 4,733 against 5,600 steps), not shown under method 2 with layer normalization; with batch normalization (v0.41) faster on every seed; on the mountain car it is equal, not faster; TQC is not faster; the default CrossQ is slower |
| v0.17.0 | Trust region and gradient-free: TRPO and ARS | ARS gates met (cart-pole version 3 after the zero start, every seed 500); TRPO gate met with the reward scaled by 0.1; without the scaling met in version 2 (v0.41: normalized values, 400,000 steps, every seed, IQM −154) |
| v0.18.0 | Imitation with demonstrations: GAIL | removed in v0.39: gate version 3 was met at the margin after the optimizer fix (IQM −33 against −50, 70 % of seeds), but some seeds ended far from the expert, and the remedy needs second derivatives that gopher-learn will not provide |
| v0.19.0 | Goal-conditioned learning: HER | done: online hook for td3, sac and dqn (gates met on fresh seeds), offline for td3 |
| v0.20.0 | Documentation and guides, before the release | done: the decisions it listed are taken (see its section); what is open is in [docs/open-items.md](docs/open-items.md) |
| v0.21.0 | Evaluation across seeds: IQM, bootstrap intervals, performance profiles | done |
| v0.22.0 | Sequential off-policy evaluation: per-decision importance sampling, sequential doubly robust, fitted Q evaluation | done |
| v0.23.0 | Observation normalization with saved statistics | done; the scaling gate's first clause was not met (its premise was wrong), its version 2 with unequal scales and the gate with shifted inputs are met |
| v0.24.0 | Checkpoints and resume of training runs | done for `pg` (PPO, A2C, TRPO, also on multi-discrete actions), `dqn` (also branching), `sac` and `td3`; the gates are met; coverage of every package is at 95 % or more |
| v0.25.0 | Constrained reinforcement learning | done: Lagrangian PPO and SAC with a PID multiplier and costs of the action; gates with binding limits met (PPO v3, SAC v2); see [gates](docs/gates.md) |
| v0.26.0 | Structured spaces | done: the spaces, branching DQN (gate met, checkpoints) and PPO, A2C and TRPO on multi-discrete actions (gate met) |
| v0.27.0 | Rainbow as one configuration, measured | done: `dqn.Rainbow()`; gate v2 met at the margin (IQM 457, 70 % of seeds); comparison with the single improvements met, prioritized replay alone is as good |
| v0.28.0 | Advantage-weighted behaviour cloning (MARWIL) | done: `offline.MARWIL`; gate met (6.8 times the return of cloning) |
| v0.29.0 | Randomized ensembled double Q-learning (REDQ) | done: REDQ in `sac`; gate met (median 3,100 against 5,200 steps to −200, faster on every seed) |
| v0.30.0 | Asynchronous actors and learner with V-trace | done: gate version 2 met (four actors 4.05 times the throughput of one with slow steps, and as good); version 1 tested a cheap environment, where the learner is the bottleneck |
| v0.31.0 | Hyperparameter search without dependencies | done: `tune` with random search, TPE and median pruning; both gates met (toy 0.995; tuned SAC beats the default on every seed); tuned configurations for cart-pole and the grid goal followed in v0.40 |
| v0.32.0 | Bandits with action features and neural bandits | done: shared LinUCB and a neural-linear model; both gates met |
| v0.33.0 | Continuous bandit actions with adaptive partitions | done: `bandit.Interval`; gate met (regret 0.07 of a fixed grid's) |
| v0.34.0 | Metrics for services: counters, gauges, histograms, exposition | done for the agent: package `metrics`, function-backed instruments and `agent.RegisterMetrics`; exports of training loops and labels are open |
| v0.35.0 | Recurrent DQN with sequence replay | done: `recurrent.TrainDQN`; gate met (nine of ten seeds answer every cue at delay 30) |
| v0.36.0 | Random network distillation for exploration | done: `rnd` with `DecaySteps` and `envs.SparseGrid`; gate version 2 met at the margin (7 of 10 seeds reach the goal; the bonus finds it sooner, 0.80 [0.52, 1.00]) |
| v0.37.0 | State-dependent exploration for Gaussian policies | done: `pg.Config.GSDE`; gradients checked, pendulum gate met (IQM −173); not better than the default (−159), reported |
| v0.38.0 | One shape for every learner | done: `Train(ctx, env, Config)` with `Config.Progress`, `Result.Policy()`, `ErrConfig`, `Write`/`Read` and `Save`/`Load`; the proposals of the API review |
| v0.39.0 | gopher-learn v1.0; CrossQ with batch normalization; checkpoints for every learner but async | done: GAIL removed, checkpoints done; the gopher-learn work moved to v0.41 |
| v0.40.0 | Work that needs no change in gopher-learn | done: C51 with its gate met (IQM 500, every seed); stored recurrent state (experimental); box actions for `async`; constraints for A2C and TRPO and several costs; the trunk-and-head learner and the log without per-sample allocations; tuned configurations for cart-pole and the grid goal, both gates met |
| v0.41.0 | gopher-learn v0.21: CrossQ with batch normalization, NeuralUCB, the worker pool | done: CrossQ with batch normalization, gate version 3 met (faster than SAC on every seed, 0.99 [0.97, 1.00]); NeuralUCB, gate met; ONNX reads batch normalization; no allocations from the worker pool |
| v1.0.0 | Stable API | **released 2026-12-28**, on gopher-learn v0.21.0: the first tag, with everything from v0.1 to v0.41 |
| 1.x | Additions without breaking changes | next: candidates in [docs/open-items.md](docs/open-items.md#4-features) and [IDEAS.md](IDEAS.md) |

Performance and efficiency are gates of every version, not only of v0.15: each new algorithm comes with an allocation check per step and a benchmark in `bench_test.go` (see v0.15).

## v0.1.0 — Environments, rewards and transitions

Goal: the ground every later version stands on. An agent needs something to act in, a description of what it sees and does, a way to say what a good outcome is, and a record of what happened; tests need environments whose best policy is known.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Spaces | `Discrete(n)` and `Box(low, high)` describe observations and actions: size, bounds, `Contains`, `Sample(rng)` and the length of the vector a network sees (one-hot for discrete values). | done |
| FR-02 | Environments | An interface `Env` with `Reset(rng)` and `Step(action)` returning observation, reward, `Terminated` and `Truncated`; wrappers for a time limit, scaled observations and scaled rewards. | done |
| FR-03 | Environments for tests | Cart-pole (classic control with a known solution), a multi-armed bandit, a contextual bandit with a linear reward, a chain with a delayed reward and an environment whose reward changes at a known step (drift). All seeded. | done |
| FR-04 | Transitions | `Transition` (state, action, reward, next state, done, the probability of the action under the policy that chose it) and a log of transitions that many goroutines append to, with bounded size and sampled batches; saved and loaded as versioned JSON that is validated and fuzz-tested when read, in the style of gopher-learn `persist`, which saves the networks. | done |
| FR-05 | Episodes and evaluation | Running a policy on an environment for a number of episodes with return, length and a running mean; prequential reward on a stream. | done |
| FR-06 | Reward functions | An interface `Reward` that scores a transition (state, action, next state and the outcome the application reports) as a number, so the logic of what counts as good lives in one tested place instead of being spread over the service. Building blocks: a weighted sum of named terms (each term is logged, so one can see which part drives the reward), penalties for limits (a cost above a budget, an action that is not allowed), clipping and running normalization of the reward, and potential-based shaping, which speeds up learning without changing which policy is best. Environments take a `Reward`, so the same function is used in tests and in production. | done |
| NFR-01 | Reproducible | The same seed gives the same episodes, bit for bit. | done |
| NFR-02 | Safe for concurrent use | The log of transitions passes the race detector under many writers and one reader (tested). | done |
| NFR-03 | Shaping keeps the best policy | On the test environments, potential-based shaping leaves the best policy unchanged and reaches it in fewer steps (tested). | done |
| NFR-04 | Pure Go | Only the standard library and gopher-learn; builds with `CGO_ENABLED=0`, for 32-bit and WebAssembly (CI). | done |

## v0.2.0 — Contextual bandits and off-policy evaluation

Goal: the most common case in a service first. When an action changes only the reward right after it, not the states that follow, a contextual bandit learns faster, is easier to check and is enough.

- **Done:** epsilon-greedy, LinUCB and Thompson sampling with linear models, learning one record at a time.
- **Done:** off-policy evaluation from logged transitions: inverse propensity scoring, self-normalized IPS and doubly robust estimates, with confidence intervals. It estimates how a new policy would have done on the data the old one collected.
- A test that the estimate lies close to the true value of a policy on a synthetic bandit, and that it ranks a better and a worse policy correctly.

## v0.3.0 — Policy gradients: actor-critic and PPO

Goal: actions that also change the future. A policy network (softmax for discrete actions, a Gaussian with a learned standard deviation for continuous ones) and a value network (critic) learn from rollouts.

- **Done:** rollout buffer with generalized advantage estimation (GAE) in `rollout`.
- **Done:** advantage actor-critic (A2C) and PPO in `pg` with the clipped objective, normalized advantages, an entropy bonus with a linear schedule, gradient clipping and an early stop when the KL divergence grows too large.
- **Done:** cart-pole is solved (mean return of 500 over 100 episodes) by PPO with seed 1 in 100,000 steps, in a test. The same holds for seeds 2 and 3.
- **Done:** a Gaussian policy with a learned standard deviation for continuous actions (`pg.Train` on a `space.Box`, `pg.Mean` for evaluation). PPO solves the pendulum with the reward scaled by 0.1 (−151 on seed 1 after a million steps). See [docs/policy-gradients.md](docs/policy-gradients.md#continuous-actions).

Prerequisite in gopher-learn: training an `nn.Network` with a gradient at its outputs that the caller computes, instead of a fixed loss against a target. It is in gopher-learn master since v0.15 (`nn.Network.TrainBatchGradient`, `nn.Gradient`); gopher-reward requires the tagged gopher-learn v0.15.0. The losses of PPO, actor-critic, DQN (v0.4) and SAC (v0.7) are written here and handed to gopher-learn as that gradient; batched training on all cores, the optimizers and the persistence of the networks stay in gopher-learn.

## v0.4.0 — Value-based learning: DQN with a replay buffer

Goal: reuse of old experience for discrete actions. PPO is on-policy and throws its rollouts away; DQN learns from a replay buffer.

- **Done:** DQN and Double DQN with a target network (hard copy or soft update) and a replay buffer.
- **Done:** the replay buffer builds on the log of transitions of v0.1 and is safe for concurrent use: the service appends while training samples batches.
- **Done:** robustness. The default is the squared error, and `KeepBest` keeps the checkpoint with the best return on separate check episodes. On fresh seeds 61 to 84 cart-pole is solved in 24 of 24 runs, against 16 of 24 without it. See [docs/dqn.md](docs/dqn.md).
- **Done (optional):** prioritized replay, `Config.Prioritized`, with a sum tree and importance weights. Off by default; on cart-pole it solves 8 of 8 seeds against 7 of 8 uniform, which is not significant. See [docs/dqn.md](docs/dqn.md#prioritized-replay).

## v0.5.0 — Agents in production

Goal: the reason gopher-reward exists. An agent that runs inside a Go service and adapts without breaking.

- **Done:** `agent.Act` returns the action, its probability and an event ID; `Reward(id, reward)` attaches the reward later. The live policy learns online.
- **Done:** `Outcome(id, outcome)` with the reward function from v0.1, and expiry of rewards that never arrive (`DefaultReward` after `Expiry`).
- **Done:** training runs in the background on a snapshot of the log; only the evaluation and the swap hold the lock, so `Act` does not wait for the fit.
- **Done:** drift detection with ADWIN from gopher-learn on the rewards; after a change, retraining uses only the events since.
- **Done:** the guardrail: a candidate goes live only when its SNIPS lower bound on the newest events is above the live policy's point estimate; versions and rollback.
- **Done:** limits on exploration in production: `MinProbability` gives every action a floor in the served probabilities, and the guardrail judges the floored policy.
- **Done:** save and load of the agent's state (`Agent.Write`, `agent.Read`): the live policy, the logged events, versions, waiting decisions and the drift detector. The bandit learners write and read with `bandit.Write` and `bandit.Read`.

## v0.6.0 — Temporal context: stacked states and recurrent policies

Goal: decisions that depend on more than the current state.

- **Done:** stacked states (the last k observations) as a wrapper first, `env.Stack`: they work with every algorithm above. DQN solves a two-step memory task with them (0.487 without, 1.000 with the last two observations).
- **Done:** GRU and LSTM layers with hand-written backpropagation through time (checked against numerical gradients) and a recurrent PPO in the `recurrent` package. Both cells solve `envs.DelayedCue` with delay 5 and delay 30 without stacking (1.000 on 500 episodes). The earlier single-step actor-critic stayed at chance for delay 30; clipped PPO over whole episodes with GAE did not.
- **Done in v0.14:** the ONNX export of the recurrent layers (see v0.14).

## v0.7.0 — Continuous control: SAC

Goal: an off-policy algorithm for continuous actions. Soft actor-critic with two critics and a learned entropy temperature, on the replay buffer of v0.4.

- **Done:** `sac.Train` with a squashed Gaussian policy, two critics and target critics, the reparameterized actor gradient (checked numerically), and a learned temperature. The pendulum environment `envs.NewPendulum` is the test problem: about −177 per episode with seed 1 after 15,000 steps (random play about −1200), and −175 to −183 over eight seeds. See [docs/sac.md](docs/sac.md).
- **Done:** a second continuous environment, the mountain car (`envs.NewMountainCar`), with a sparse goal; PPO with a Gaussian policy reaches the flag on seed 2 (see [docs/environments.md](docs/environments.md)).
- **Done:** parallel environments: `env.Pool` steps several environments on all cores; the benchmarks show when it helps.

## v0.8.0 — Interop and tooling

- **Done:** ONNX export of networks through gopher-learn (`export`), with the meaning of the outputs per algorithm. The export is checked for determinism, not by an ONNX runtime.
- **Done:** the `gopher-reward` command: `eval` (offline estimates of a saved bandit policy on a CSV log), `serve` (an agent over HTTP, with its state saved on shutdown) and `train` (DQN on cart-pole, SAC on the pendulum, network written in the gopher-learn format and optionally as ONNX). See [docs/tooling.md](docs/tooling.md).
- **Done:** training of policy gradients from the command: `gopher-reward train -algo ppo|a2c` on any built-in environment, with `-scale` for the continuous ones.
- **Done:** a reader for the ONNX files (`export.ReadNetwork`, `export.LoadNetwork`): a protobuf decoder in the package and the rebuilding of the dense network from the graph. Round trips and corrupted files are tested; the synthetic data set `export/onnx` is read back in the data tests.

## v0.9.0 — Developer experience

Guides for every algorithm, runnable examples with their output, error messages that say what to do. Comes after the technical work.

- **Done:** runnable examples with their output for every algorithm: DQN, SAC, TD3, the agent, bandits, policy gradients, rewards, cart-pole, ARS, HER, GAIL, offline learning, action masks and the ONNX export (`examples/`, expected outputs in gopher-reward-data, checked by `examplesets -check`).
- **Done:** five use cases with known truths (pricing, churn, inventory, maintenance, HVAC): simulators, data sets, examples and measurements over several seeds in [docs/usecases.md](docs/usecases.md). They show where the methods work and where they fail.
- **Done:** guides for every algorithm in [docs/](docs/), including the use cases' lessons and the policy-gradient guide.
- **Partly done:** error messages that say what to do. Rewritten: the configuration checks of `sac`, `td3`, `pg`, `dqn`, `ars`, `gail`, `her`, `eval`, `ope`, `agent`, `bandit`, `offline`, `space`, `env`, `reward`, `recurrent`, `transition`, `envs`, `mask` and `sumtree`. Open: the messages that read and write files (`export`, `agent` persistence, `bandit` persistence, `recurrent` readers), `cmd/gopher-reward` and the internal use cases.

## v0.10.0 — DQN building blocks

Goal: the standard improvements of value-based learning, each one switchable, so that a rainbow-style agent is a configuration and not a fork.

- **Done:** dueling networks, `dqn.Config.Dueling`: the head outputs a value and an advantage per action; folded into one network with one output per action for `Result.Q`.
- **Done:** n-step returns, `dqn.Config.NSteps`, with the discount `Gamma` to the power `NSteps`; a terminal step ends every window, a truncated episode drops its incomplete windows.
- **Done:** noisy networks, `dqn.Config.Noisy` with `NoisySigma`: factorised Gaussian noise in the head, resampled for each action and update; it replaces ε-greedy.
- **Done:** distributional QR-DQN, `dqn.Config.Quantiles`: quantile Huber loss, acting on the mean. C51 is not built; the quantile variant covers the distributional case.
- **Done:** the variants are tested for the adjoint of the head mapping, the folding, the gradient of the quantile loss (against finite differences), the n-step returns, and that each variant learns cart-pole. See [docs/dqn.md](docs/dqn.md#variants).
- **Not done:** the rainbow configuration with all switches on is not measured yet.

## v0.11.0 — Continuous control complete

Goal: every combination of discrete or continuous actions, with or without memory, has an algorithm.

- **Done:** TD3 (twin critics, delayed policy updates, target smoothing) in `td3`. `Config.DDPG` is the preset for DDPG: one critic, a policy update at every step, no smoothing. Pendulum, 15,000 steps: TD3 −181, DDPG −178. See [docs/td3.md](docs/td3.md).
- **Done:** recurrent PPO for continuous actions: `recurrent.Train` on a `space.Box` uses a Gaussian policy with one learned log deviation per action dimension, on top of the GRU or LSTM. `envs.NewDelayedTarget` is the continuous memory task; the recurrent policy answers the cue exactly after 150,000 steps (delay 5), the blind answer would score −1.
- **Gate met:** the Gaussian gradients are checked against finite differences; TD3 and DDPG swing the pendulum up with fixed seeds; the recurrent Gaussian policy solves the delayed target.

## v0.12.0 — Offline learning

Goal: learn from logs, the transitions the service already recorded, and check the result with the estimator before it goes live.

- **Done:** behaviour cloning (`offline.BehaviourCloning`) for discrete and continuous actions, the baseline.
- **Done:** CQL (`offline.TrainDiscrete`, `offline.CQL`) and IQL (`offline.IQL`) for discrete actions; BCQ (`offline.BCQ`) for discrete actions.
- **Done:** continuous IQL (`offline.TrainContinuousIQL`), TD3+BC (`td3.TrainOffline` with `BehaviourWeight`) and the conservative critic penalty for continuous actions (`ConservativeWeight`).
- **Gate, met:** on a log of random cart-pole play, CQL, IQL and BCQ reach 160, 499 and 296 against 21 for behaviour cloning; on a pendulum log, TD3+BC, the conservative variant and continuous IQL keep the rod up (−182, −184, −191) without environment steps during learning; the doubly robust estimate agrees with the truth within 0.03 on a held-out contextual bandit log. See [docs/offline.md](docs/offline.md).
- **Not in v0.12:** GAIL and other imitation from demonstrations without rewards (v0.18); recurrent offline learning.

## v0.13.0 — Action masks

Goal: an agent in a service must not choose an action that is not allowed (a price above a limit, a locked slot).

- **Done:** `ActionMask` for PPO and A2C (`pg`), DQN in all its variants (`dqn`) and a discrete SAC (`sac.TrainDiscrete`, which the library did not have: its SAC was continuous only). Evaluation through `MaskedGreedy` and `GreedyDiscrete`. Shared code in `internal/mask`. See [docs/masks.md](docs/masks.md).
- **Gate, met:** masked agents never play the forbidden arm (0 pulls in every algorithm); without a mask, PPO, DQN and discrete SAC learn from a −1 penalty on the forbidden arm alone to pick the best allowed arm.

## v0.14.0 — Export complete

- **Done:** ONNX export of the GRU and LSTM layers (`export.GRU`, `export.LSTM`, `export.SaveGRU`, `export.SaveLSTM`), with the state as inputs and outputs, so a recurrent policy runs outside Go. The GRU uses ONNX's gate convention (the update gate is one minus the package's, which the writer negates); the LSTM's gates are reordered to ONNX's i, o, f, c.
- **Done:** readers `export.ReadGRU` and `export.ReadLSTM` (and `LoadGRU`, `LoadLSTM`) invert the conversion. `export.ReadNetwork` reads only dense networks, so the recurrent gate names the new readers.
- **Gate met:** the round trip Go → ONNX → Go reproduces the outputs and states (`export/recurrent_test.go`); the models in `gopher-reward-data/export/recurrent` are read back in `internal/datatest` and checked by `verify_onnxruntime.py` with ONNX Runtime 1.19, with a largest difference of about 1e-7.

## v0.15.0 — Performance

Goal: measured efficiency, not claims. The numbers go into the documentation and every later version is compared with them.

- **Done:** benchmarks for steps per second and allocations of every algorithm, the replay log and the environments (`bench_test.go` per package).
- **Done:** allocation budgets (`budget_test.go`) for DQN, TD3, SAC, PPO and recurrent PPO, and for an environment step. The counts are taken on one processor, so they do not depend on the machine.
- **Done:** profiles (pprof) of the hot paths, with the findings in [docs/performance.md](docs/performance.md). The largest cost in the training loops is the goroutine hand-off in `gopher-learn/nn`, which the parallel batch arithmetic pays for.
- **Done, changed:** the replay sampling (`transition.Log.SampleInto`), the per-sample predictions (`internal/infer`), the SAC and TD3 update buffers and the recurrent cells no longer allocate per sample or per step. Every change left the seeded training results bit for bit unchanged.
- **Changed:** the comparison with another framework is not in the repository, by the maintainer's decision. The repository reports its own numbers in `docs/performance.md`.
- **Gate:** no regression against the benchmark numbers of the documentation beyond an agreed tolerance; the allocation budgets are enforced by the tests.

## v0.16.0 — Sample-efficient SAC variants

- **Done:** TQC (quantile critics with truncation) with `sac.Config.Quantiles`, `Critics` and `Drop`; the quantile loss is checked against finite differences.
- **Done, changed:** CrossQ with `sac.Config.CrossQ` (no target networks). It uses layer normalization in the critics, not batch normalization, because gopher-learn has no batch normalization.
- **Done:** `sac.Config.Beta1`, the Adam first moment; the CrossQ paper uses 0.5.
- **Gate met for the pendulum, with CrossQ at β₁ 0.5 and 256 units:** on fresh seeds 81 to 86, steps to −200 are 4,733 on average against 5,600 for SAC (four seeds faster, one slower, one equal). Test: `TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum`, about 45 minutes with other runs on the machine.
- **Gate version 2 (method 2), not met:** on the confirmation seeds 101 to 110, medians of 4,600 steps (CrossQ) against 5,200 (SAC), but the probability that CrossQ is faster, 0.74 [0.48, 0.95], is not above 0.5 at the lower end. See [docs/gates.md](docs/gates.md).
- **Not met, mountain car:** the same setting solves the same seeds as SAC, and the first flag comes at the same episode on all but one seed. Equal, not faster. The measure counts episodes, not steps.
- **Not met, TQC:** not faster than SAC on the pendulum (5,533 against 5,633 on the tuning seeds).
- **Open decision:** the default CrossQ (β₁ 0.9, 64 units) is slower than SAC (8,533 steps on the tuning seeds). The gate holds for the paper's setting only. See [docs/sac.md](docs/sac.md#variants-tqc-and-crossq).

## v0.17.0 — Trust region and gradient-free

- **Done:** TRPO in `pg.TRPO` with `Config.MaxKL`: conjugate gradient, a line search, a finite-difference Fisher-vector product and a critic fitted by `Epochs`. The KL of every accepted step stays under the limit; the gradients are checked against finite differences.
- **Gate met for TRPO:** cart-pole reaches 500 on seeds 1 to 3. The pendulum reaches −159 to −175 on seeds 1 to 3, but only with the reward scaled by 0.1 during training. On seeds 4 to 6, a further check gives −169, −173 and −207.
- **Not met for TRPO without the scale:** the critic learns the returns of the unscaled pendulum slowly. `pg.Config.NormalizeValues` trains it on normalized returns: on the tuning seeds 11 to 16 the mean goes from −260 to −172. On the fresh seeds 71 to 75 the gate gives −220, −372 and −202 on seeds 71, 73 and 74, so three of five miss −200. The gate test keeps the scaled setting. Guide: [docs/policy-gradients.md](docs/policy-gradients.md#without-the-reward-scale-normalized-returns).
- **Done:** ARS in package `ars` for small policies, parallel over an environment pool, reproducible across worker counts, with `Rollouts` episodes per candidate and a floor on the spread of the returns (`MinSpread`). Guide: [docs/ars.md](docs/ars.md).
- **Gate met for ARS on cart-pole:** a linear policy reaches 500 on seeds 1 to 3.
- **Gates version 2 (method 2):** ARS on cart-pole not met (IQM 418 against 475; seeds 107, 108 and 110 stay at 9 to 10); ARS on the pendulum met (IQM −153, every seed).
- **Gate met for ARS on the pendulum, after five gate runs:** the fresh seeds 61 to 65 give −140, −131, −180, −124 and −157 (threshold −200). Before that the gate failed on three earlier seed sets, and the guide records each failure and its diagnosis: a shared start state per iteration, a step that grows when the spread shrinks, and seeds that stay on a plateau until about iteration 5,000. The tuning used seeds 11 to 16 only.

## v0.18.0 — Imitation with demonstrations

**Removed in v0.39.** The package `gail`, its example and its guide are gone: without a gradient penalty on the discriminator, which needs second derivatives that gopher-learn will not provide, the imitator stayed unstable across seeds: version 3 of its gate met only at the margin, with three of ten seeds far from the expert. The results below stay as the record.

- **Done:** GAIL in `gail`: a discriminator trained on the expert's and the policy's state-action pairs, updated after every rollout of `pg.Train`; the policy is trained with TRPO or PPO on the reward −log(1 − D). (The guide was removed with the package in v0.39.)
- **Gate met:** on the pendulum, a TRPO imitator reaches the expert's return within 50 on seeds 1 to 3 (differences +7, −35 and −18).
- **Gate version 2 (method 2), not met:** on the seeds 101 to 110 the difference to the expert has an IQM of −66.4 against −50; seven seeds are within 50, three far off (−706, −497, −190).
- **Open, not solved:** GAIL is unstable across seeds. On the tuning seeds 11 to 16, six discriminator settings were tried. Seed 15 fails under every one, 326 to 1177 below its expert (return −167); the others are mostly within 50 of the expert. Clipping the logit of the discriminator did not help. Normalized returns for the policy learner make seed 15 better but the others worse (mean absolute difference 81 to 193), and 300,000 policy steps bring seed 15 to −94 but drop seed 16 to −215. Remedies that are not built: a gradient penalty (needs second derivatives, which gopher-learn does not have), more demonstrations, and a check of their coverage.

## v0.19.0 — Goal-conditioned learning

- **Done:** `envs.GoalEnv`, with `envs.PointGoal` (continuous, a point that must reach a goal) and `envs.GridGoal` (discrete, an agent on a grid); `her` with the future strategy, which relabels stored episodes and recomputes rewards. Guide: [docs/her.md](docs/her.md).
- **Done:** the online hook. `td3.Config.Relabel`, `sac.Config.Relabel` and `dqn.Config.Relabel` call `her.Hook` at the end of every episode, and the copies go into the replay buffer of the learner. The dqn hook needs `NSteps` 1.
- **Gate met, TD3 online:** on the gate seeds 41 to 43, success 0.95 to 1.00 with the hook and 0.00 to 0.01 without. Test: `TestHERSolvesThePointGoalOnlineWithTheHook`.
- **Gate met, SAC online:** the same configuration with `sac.Train`, on the same seeds: 1.00 with the hook, 0.01 to 0.07 without. Test: `TestHERSolvesThePointGoalOnlineWithSAC`. The configuration was not tuned for SAC.
- **Gate met, DQN online on the grid:** 10 × 10 grid, 5,000 steps, on the seeds 51 to 53: 0.71 to 0.81 with the hook, 0.04 to 0.16 without. The configuration was fixed on the tuning seeds 11 to 13. Test: `TestHERSolvesTheGridGoalWithDQNAndTheHook`.
- **Gate met, offline:** TD3 trained offline on relabelled episodes reaches 1.00 on seeds 1 to 3; without relabelling 0.00 to 0.02.
- **Gates version 2 (method 2), all four met:** on the seeds 101 to 110, success with HER 1.00 (offline TD3, online TD3, online SAC) and 0.65 (DQN on the grid), without HER at most 0.05.

## v0.20.0 — Documentation and guides, before the release

This version is the release candidate of the documentation. The stable API comes with v1.0.0, after this version and its breakdown. The list is what is still open at the time of writing.

**Decisions for the maintainer (the gates that are not met):**

- **TRPO on the unscaled pendulum:** solved in v0.41 with more budget: normalized values and 400,000 steps meet −200 on every fresh seed (version 2 of the gate).
- **CrossQ on the mountain car:** accepted as "equal, not faster" (layer normalization); not run with batch normalization.
- **GAIL on seed 15:** void; GAIL was removed in v0.39.
- **CrossQ default:** kept at 0.9 and 64 units; the guide and the example name the paper's setting (β₁ 0.5, 256 units, `BatchNorm`), which the gate of v0.41 measures.

**Still to build:**

- **Done since:** the error messages of the export reader and writer, the agent and bandit stores, `cmd/gopher-reward` and the use cases name the fix; the example sets print their stored outputs (23 since v0.41); every package is at 95 % coverage in short mode; the race detector and the 32-bit checks pass.
- **Done since, gates under method 2:** the gates of the main learners ran on the ten confirmation seeds and are met; CrossQ against SAC is met in its version 3 with batch normalization (see [docs/gates.md](docs/gates.md)).
- **External, done with gopher-learn v0.21 (v0.41):** batch normalization in gopher-learn, for CrossQ as in the paper. The goroutine hand-offs of the batch arithmetic in gopher-learn's `nn` (for speed; see [docs/performance.md](docs/performance.md)).

The complete list of what is open before a release is in [docs/open-items.md](docs/open-items.md).

## Versions after the release candidate

The versions v0.21.0 to v0.37.0 come before the stable API. The first six (A) answer what an agent in production still lacks: honest evaluation, evaluation of multi-step policies, the input scale, saved progress, hard limits and structured data. The next eleven (B) extend learning and tooling inside the same focus. Each version keeps the rules of this roadmap: tests of the public behaviour, a guide in [docs/](docs), a runnable example where the feature changes what a user does, the allocation budget of the hot path, and a gate that is written down before the measurement. A gate that is not met is reported as not met; it is not changed to fit the result.

The order follows the priorities of the maintainer. Each version lists its gate; the numbers in the gates are fixed here, and any change of a gate is recorded in the changelog.

## v0.21.0 — Evaluation across seeds

Goal: judge an algorithm on several seeds the way the spread of results demands. A single seed can pass or fail a gate by chance, and so can a mean over three runs.

- **Done in this version:** package `stats` for score matrices (tasks by runs): the interquartile mean (IQM) over all runs of all tasks, stratified bootstrap confidence intervals (resampling within each task), performance profiles with confidence bands, the probability of improvement of one algorithm over another, and the optimality gap.
- **Done in this version:** the guides report IQM and intervals for multi-seed results, and the new gate test checks the coverage of the interval. The existing gate tests keep their thresholds and are not rewritten.
- **Gate:** on synthetic data with a known IQM, a 95 % interval contains the true value in between 90 % and 99 % of 200 experiments (measured: 92.5 %); the functions reproduce hand-computed values on fixed inputs. Met.
- **Not included:** plotting. Output is text and plain numbers.

## v0.22.0 — Sequential off-policy evaluation

Goal: judge a policy whose decisions depend on earlier states on logged episodes. The one-step estimators of v0.2 are not enough once an action changes the next state.

- **Done in this version:** per-decision importance sampling (PDIS) over episodes, with cumulative weights, and a self-normalized variant over the episode weights.
- **Done in this version:** the sequential doubly robust estimator, with a Q-function fitted per horizon step.
- **Done in this version:** fitted Q evaluation (FQE): a Q-function of the target policy fitted on the logged episodes with `nn`.
- **Done in this version:** episode boundaries come from the `Done` flags of the log; a truncated episode is handled as documented, not silently.
- **Not included:** a sequential guardrail in `agent`. Its events are one decision each, so the guardrail stays one-step; the sequential estimators judge candidates on logged episodes.
- **Gate:** on a chain environment with known values, each estimator's mean over 50 independent logs is within 0.05 of the true value; the FQE estimate is within 5 % of the exact value; PDIS shows no bias beyond three standard errors. Met: the differences are −0.019 (PDIS), +0.008 (self-normalized), +0.001 (sequential DR) and −0.001 (FQE); see [docs/ope.md](docs/ope.md#gate).

## v0.23.0 — Observation normalization

Goal: a policy sees inputs on a usable scale, and serving uses exactly the scale that training used.

- **Done in this version:** `env.NormalizeObs`, a wrapper with running mean and variance (Welford), merged correctly across parallel environments, with clipping.
- **Done in this version:** a frozen mode for evaluation and serving; the statistics are saved and loaded with the policy.
- **Gate, first clause, not met:** cart-pole with observations scaled by 1000 does not reach 500 with PPO on seeds 1 to 3 without normalization. It does on seeds 1 and 2 and reaches 495.1 on seed 3, so the scale is not hard enough for this network. The result is recorded, the test does not fail on it.
- **Gate, second clause, met:** with normalization the result equals the unscaled run on seeds 1 to 3 (500, 500, 500).
- **Gate, second gate, met:** with the inputs shifted by +100, declared before its run: without normalization the return is 63.6, 29.3 and 71.8 on seeds 1 to 3 (below 500); with normalization, frozen, it is 500 on all three (at least 90 % of the unshifted run). See [docs/normalization.md](docs/normalization.md).
- **Done in this version:** a loaded policy in frozen mode gives identical actions (tested).

## v0.24.0 — Checkpoints and resume

Goal: a long training run survives an interruption and continues as if it had not stopped.

- **Done in this version:** a checkpoint holds the networks, the optimizer state (`nn.MarshalOptimizer`), the update and step counters, the returns so far, the three random sources and, when the environment has one, the state of the episode in progress (`env.Snapshotter`; cart-pole and the time limit have one). `pg.Checkpoint` is written and read as versioned JSON and checked on read.
- **Done in this version:** `Config.CheckpointEvery` with `Config.OnCheckpoint` for `pg` writes a checkpoint every N updates, and `pg.Resume` continues from one. Resume happens at update boundaries.
- **Gate, `pg`, met:** a run resumed from any of its checkpoints (after a save and a load) gives the same steps, the same returns and the same networks as the uninterrupted run with the same seed, bit for bit, for PPO, A2C and TRPO on cart-pole. Checked also that skipping the restore of the batch generator makes the test fail.
- **Done in this version, dqn, sac, td3:** `dqn.Resume`, `sac.Resume` and `td3.Resume` with `CheckpointEvery`/`OnCheckpoint`; the replay log is saved with its positions, the learners with their noise and targets, the temperature with its optimizer state. Gate: a resume from any checkpoint gives the same steps, updates, returns and network outputs as the uninterrupted run, bit for bit (dqn: five variants and KeepBest; sac: two critics, fixed temperature, quantile critics, CrossQ; td3: twin critics, DDPG, relabel). Mutation checks confirmed that the tests fail when the priorities, the temperature step count or the policy update count are not restored.
- **Coverage, met:** every package is at 95 % or more in short mode (`sac` 95.8 %, `dqn` 95.1 %, `td3` 97.0 %, `pg` 95.7 %). Without an environment snapshot a resume starts a new episode; the tests show this path.
- **Done later:** checkpoints of branching DQN (`dqn.ResumeBranching`) and of PPO, A2C and TRPO on multi-discrete actions, with the same resume test.
- **Not included:** resuming in the middle of a rollout; the normalization statistics (save them with `ObsStats.Write`).

## v0.25.0 — Constrained reinforcement learning

Goal: a policy that must keep a cost below a limit, not only maximize a reward. Penalties in the reward (v0.1) trade the two off with a fixed weight; a limit needs a multiplier that is learned.

- **Done in this version:** a cost signal: `env.WithCost` exposes a per-step cost next to the reward.
- **Done in this version:** Lagrangian PPO (`pg`): a multiplier learned by dual ascent towards the limit, kept at zero or more, saved in the checkpoint.
- **Gate, cost clause, met:** on a pendulum with a cost of 1 above 4 rad/s and a limit of 40 per episode, the mean cost in the last 20 % of training is 17.1, 27.2 and 12.3 on seeds 1 to 3.
- **Gate, return clause, not met:** the return in the same part of training is 17 to 33 % below the unconstrained run (−32.7 %, −21.0 %, −17.2 %), so it is outside 20 % on seeds 1 and 2. The gate was not changed. See [docs/constraints.md](docs/constraints.md).
- **Done in this version:** Lagrangian SAC (`sac.Config.Constraint`): a cost critic, a learned multiplier, checkpoints that include both. Unit, resume and corruption tests pass.
- **Gate, SAC, passed but weak:** the cost and return clauses hold on seeds 1 to 3 (mean cost 8.8, 10.0, 10.7 against a limit of 40), but the multiplier stays at zero, so the limit never binds and the gate does not test the dual step. The gate was not changed.
- **Done later:** a PID controller for the multiplier (`KP`, `KD`, `Smoothing` next to the integral gain), shared by PPO and SAC, and `env.WithActionCost` for costs of the action.
- **Gates, version 2 and 3, met:** under method 2 of [docs/gates.md](docs/gates.md) and with tasks where the limit binds. PPO (v3): cart-pole with a cost for the distance from the centre, limit 10, final greedy policy on seeds 111 to 120: cost IQM 4.09, normalized return 1.00, the unconstrained cost IQM 43.5. SAC (v2): pendulum with a torque cost, limit 40, seeds 101 to 110: cost IQM 39.2 against 77.4 without the limit, normalized return 1.00. PPO v2 (training episodes) met its cost clauses and missed its return clause (IQM 0.78 of 0.8). The reasons for the new tasks (PPO does not learn the unscaled pendulum; the speed cost cannot be lowered without giving up the swing-up) are in [docs/gates.md](docs/gates.md#why-the-constrained-gates-changed).
- **Not included:** second-order methods and shields; constraints for A2C, TRPO and TD3.

## v0.26.0 — Structured spaces

Goal: services have structured inputs and several decisions at once. The spaces of v0.1 are one discrete or one continuous value; that is not enough.

- **Done in this version:** `space.Dict` and `space.Tuple` for observations, flattened in a fixed order with one-hot encoding for discrete parts; `space.MultiDiscrete` and `space.MultiBinary`.
- **Done in this version:** branching DQN (`dqn.TrainBranching`) for multi-discrete actions: one head per dimension, the value of an action is the sum of its choices.
- **Gate, met:** on the dials environment (two dials with three settings each, horizon 10), the greedy return over the last fifth of training is 9.65, 9.71 and 9.62 on seeds 1 to 3, against a threshold of 8.5; a random policy scores about 3.3. The dictionary observation gives the same return as the flat one.
- **Done in this version, not breaking:** the new spaces implement the existing `Space` interface, which did not change. See [docs/spaces.md](docs/spaces.md).
- **Done later:** PPO, A2C and TRPO on multi-discrete actions (one softmax per dimension; log-probability, entropy and KL summed over the dimensions), `pg.MultiGreedy`, checkpoints. Gate (method 2, seeds 101 to 110): PPO on the dials, greedy IQM 10 of 10, every seed 10.
- **Done later (v0.39):** action masks together with multi-discrete actions, in `pg` and in branching DQN.

## v0.27.0 — Rainbow as one configuration

Goal: the combination of the value-based improvements is a configuration, and its result is measured.

- **Done in this version:** `dqn.Rainbow()`, a preset with double, dueling, n-step, noisy networks, prioritized replay and quantile returns (the quantile variant instead of the categorical one, as documented in v0.10).
- **Done in this version:** the preset is in `dqn/rainbow.go`.
- **Gate, cart-pole, not met:** greedy mean over 100 episodes after 80,000 steps, threshold 400: seed 1 449.5, seed 2 500.0, seed 3 143.0. Two of three seeds pass; the gate needs all three. The gate was not changed. The preset's values were fixed before the run, so this is the result of the preset as it stands.
- **Gate v2, met at the margin:** under method 2 of [docs/gates.md](docs/gates.md), seeds 101 to 110, greedy return over 100 episodes after 80,000 steps: IQM 457 [345, 498] against 400; seven of ten seeds reach 400 (exactly the 70 % required); 163, 270 and 321 do not.
- **Comparison, met:** the preset's IQM is at least 0.9 times the best single improvement on the same seeds. The best is prioritized replay alone (IQM 493.9, preset 457.1); the probability that the preset beats it is 0.37. The grid-goal comparison of version 1 cannot be run as written (the preset uses three-step returns, the grid needs the one-step relabelling hook); see [docs/dqn.md](docs/dqn.md#rainbow).

## v0.28.0 — Advantage-weighted behaviour cloning (MARWIL)

Goal: learn from logs that contain good and bad decisions, weighting the good ones.

- **Done in this version:** `offline.MARWIL`: behaviour cloning weighted by `min(exp(β·A/c), MaxWeight)`, with `A` the discounted Monte Carlo return minus a learned value and `c` the root of a moving average of `A²`. Discrete and continuous actions. Guide: [docs/offline.md](docs/offline.md#advantage-weighted-cloning-marwil).
- **Gate, met (method 2):** on logs of random cart-pole play (200 episodes per seed, seeds 101 to 110), MARWIL's greedy return over cloning's: IQM 6.83 [5.23, 12.5] against the threshold 2; every seed meets it. Version 1 of the gate (seeds 1 to 3) was replaced by this declaration before any run.

## v0.29.0 — Randomized ensembled double Q-learning (REDQ)

Goal: sample efficiency for SAC from many critics and many updates per step, with a bias control.

- **Done in this version:** `sac.Config.REDQ` with an ensemble of N critics; each target takes the minimum over a random subset of M critics; the update-to-data ratio (`UpdatesPerStep`) up to 20.
- **Done in this version:** `sac.Config.REDQ` with `Critics` (default 10) and `Subset` (default 2), the subset drawn anew for every sample; the policy follows the mean of all critics; checkpoints hold every critic and its target, and a resume is the same bit for bit; a stored REDQ checkpoint has a read test. Guide: [docs/sac.md](docs/sac.md#redq).
- **Gate, met (method 2, replaces the planned report on seeds 91 to 93):** with five updates per step, the steps until five training episodes reach −200 on the pendulum: median 3,100 for REDQ against 5,200 for SAC on the confirmation seeds 101 to 110, faster on every seed; probability of improvement 1.00 [1.00, 1.00]. The allocation budget of SAC's default configuration holds unchanged.

## v0.30.0 — Asynchronous actors and learner with V-trace

Goal: throughput for a service that can use several cores: actors collect trajectories while the learner trains.

- **Done in this version:** package `async`: actor goroutines run environments with the latest policy snapshot they have; the learner consumes batches of fragments and corrects for the policy lag with V-trace, using the probability of every action under the snapshot that chose it. Guide: [docs/async.md](docs/async.md).
- **Done in this version:** versioned snapshots; the policy lag of every fragment is measured and reported (`Result.MeanLag`, `Result.MaxLag`), with the throughput.
- **Gate, not met (method 2):** with four actors and 450,000 steps, 1.5 times the 300,000 of the synchronous A2C gate, the greedy cart-pole return had an IQM of 467 [368, 500] against 475; six of ten seeds reach it (70 % required). With one actor every seed reached 500. Four actors ran at a median of 9,400 steps a second, one at 10,300, while ten runs shared the machine; the largest lag was 44 against 3. The gate was not changed; a version 2 needs a fresh declaration on the seeds 111 to 120.
- **Not included:** several machines; reproducible runs (the actors and the learner race).

## v0.31.0 — Hyperparameter search

Goal: find a good configuration for a new environment without an external tool.

- **Done in this version:** package `tune`: random search and a tree-structured Parzen estimator over a `tune.Space` (uniform, log-uniform, integer, choice); pruning from intermediate reports (median rule); reproducible for a seed, also with trials in parallel (rounds of `Parallel` trials). Guide: [docs/tune.md](docs/tune.md).
- **Done in this version:** results saved as JSON; the best configuration is printed as Go code.
- **Gate, toy objective, met (method 2):** TPE finds 0.995 of the optimum in 100 trials (IQM [0.989, 0.999], every seed); random search reached 0.63 to 0.98.
- **Gate, SAC on the pendulum, met (method 2):** the configuration found on the development seeds 1 and 2 (`LearningRate` 0.002254, `Tau` 0.008371, `UpdatesPerStep` 3, `Warmup` 917, `BatchSize` 256) beats the default after 4,000 steps on every confirmation seed: median −156.7 against −263.4, probability of improvement 1.00 [1.00, 1.00].
- **Done later (v0.40):** tuned configurations for cart-pole and the grid goal, both gates met.

## v0.32.0 — Bandits with action features and neural bandits

Goal: decisions where the candidate actions are described by features, such as prices or offers.

- **Done in this version:** action-dependent features: each candidate gives a feature vector; a shared linear model (`bandit.SharedLinUCB`) and a neural model in the neural-linear form (`bandit.NeuralLinear`: a network for the reward, the confidence bound from a ridge model on its last hidden layer) use the same vectors. NeuralUCB proper needs per-sample weight gradients, which gopher-learn does not give; this is documented. Guide: [docs/bandits.md](docs/bandits.md#actions-described-by-features).
- **Done in this version:** decisions with a fixed number of candidates are flattened into a context (`bandit.Flatten`) for the transition log, and `bandit.FeaturePolicy` and `bandit.SharedRewardModel` adapt the learners to the estimators of package `ope`.
- **Gate, shared model, met (method 2):** on a pricing task with 20 prices and a customer segment, the rounds the shared model needs to reach 99 % of the optimal revenue over the rounds of separate per-price models: IQM 0.283 [0.195, 0.552] against at most 0.99, nine of ten seeds. The roadmap's 95 % is met by both models within the first window of 200 rounds, so the declaration took 99 %.
- **Gate, neural model, met (method 2):** on a reward with a peak in three features, the neural-linear model's reward over the last 500 of 3,000 rounds over the oracle's: IQM 0.998 against 0.9, every seed; the shared linear model reached 0.61 to 0.64.

## v0.33.0 — Continuous bandit actions

Goal: a price or a dose is a number in an interval, not one of a few arms.

- **Done in this version:** `bandit.Interval`, a bandit over an interval with an adaptive partition: each leaf is chosen by an upper confidence bound and is split into halves when it has `SplitAfter` rewards; the samples of a leaf go on to its halves. Guide: [docs/bandits.md](docs/bandits.md#actions-in-an-interval).
- **Done in this version:** the logged probability of a chosen action is the probability of its leaf; the density is that probability divided by the width of the leaf (`IntervalChoice.Density`), which is documented, so the estimators of v0.22 work. `Epsilon` mixes in uniform play so that every action has a positive density.
- **Gate, met (method 2):** on a pricing task with a known optimal price, the regret of the adaptive partition over 5,000 rounds divided by that of a fixed grid with as many intervals as the partition ended with: IQM 0.07 [0.058, 0.088] against at most 0.99, every seed.

## v0.34.0 — Metrics for services

Goal: an agent in a service can be watched with the tools the service already has.

- **Done in this version:** package `metrics`: counters, gauges and histograms without dependencies, a registry, and a handler in the text exposition format.
- **Done in this version:** `NewCounterFunc` and `NewGaugeFunc` read a value that another type keeps; `agent.Stats` counts decisions, rewards, expired decisions, drifts, swaps and rollbacks, and `agent.RegisterMetrics` exports them. See [docs/metrics.md](docs/metrics.md).
- **Gate, met:** the output parses with a parser written in the tests, the write errors are returned, and the instruments and the agent export are race-tested while four goroutines decide. The allocation budget of `Act` with `Reward` holds (8.9 allocations, budget 15, unchanged by the counters).
- **Not done yet, open:** exports of the training loops (progress, losses) and labels.

## v0.35.0 — Recurrent DQN with sequence replay

Goal: value-based learning for decisions that depend on the past, without stacking a fixed number of observations.

- **Done in this version:** `recurrent.TrainDQN`: a recurrent Q-network with a GRU or LSTM layer; sequence replay with fixed-length windows, a burn-in period, double-Q targets from a target network and value rescaling. The windows start with a zero state, and the gradient flows back through the burn-in steps too; both are documented. Guide: [docs/temporal.md](docs/temporal.md#recurrent-dqn).
- **Gate, met (method 2):** on `envs.DelayedCue` with delay 30 after 100,000 steps, recurrent DQN answers every one of 500 cues on nine of ten seeds (IQM 1.0; seed 103 stays at chance); feed-forward DQN without stacking stays at chance (IQM 0.476 against at most 0.6, every seed).

## v0.36.0 — Random network distillation

Goal: exploration when the reward is rare and nothing guides the agent to it.

- **Done in this version:** package `rnd`: an intrinsic reward from the error of a predictor network against a fixed, randomly initialized target network; the observations are normalized with running statistics (as in v0.23) and clipped; the bonus is normalized and added with a coefficient by an environment wrapper. Guide: [docs/exploration.md](docs/exploration.md#random-network-distillation-rnd).
- **Done in this version:** `envs.SparseGrid`, an n × n grid with the reward only at the far corner.
- **Gate, partly met (method 2):** on the 20 × 20 sparse grid after 200,000 steps, PPO's greedy policy with the bonus reaches the goal on eight of ten seeds (the first clause, 70 %, is met), without it on four. The second clause, that the bonus is shown to help, is not met: the probability that a run with the bonus does better is 0.70 [0.50, 0.90], and the lower end is not above 0.5.

## v0.37.0 — State-dependent exploration for Gaussian policies

Goal: exploration noise that depends on the state, not one fixed noise per dimension.

- **Done in this version:** `pg.Config.GSDE` for PPO and A2C: the noise is a matrix applied to the actor's last hidden features, drawn at the start of every rollout and every `SDEEvery` steps (default 8); the log-probability uses the Gaussian whose variance depends on the state; the log standard deviations are learned with Adam and kept in checkpoints. Guide: [docs/exploration.md](docs/exploration.md#state-dependent-exploration-gsde).
- **Gate, met:** the gradients of the log-probability and the entropy agree with finite differences (`pg/sde_test.go`). On the scaled pendulum after a million steps, PPO with gSDE reaches an IQM of −173 [−263, −166] against −200, nine of ten seeds (method 2). **The gap is reported:** the default Gaussian reached −159 on the same seeds, and the probability that gSDE returns more is 0.12 [0.00, 0.32]; gSDE is not better here.

## v0.38.0 — One shape for every learner

- **Done:** the proposals 2 to 9 of the [API review](docs/api-review.md): progress in the configuration of every learner, `Policy()` on every result, `eval.RunStateful` for recurrent policies, `ErrConfig` in every package with a configuration, `Write`/`Read` for streams and `Save`/`Load` for paths, `dqn.Config.Tau`, `TotalSteps` in `offline`, `ope.Probabilities` and `ope.FQE` with a context. No deprecated aliases, since nothing was released; the [change log](CHANGELOG.md) has the migration table.
- **Done:** the gates that were not met were diagnosed. ARS and GAIL had bugs (a random start of the linear policy; a new Adam optimizer at every discriminator step), RND a design flaw (a constant positive bonus), the asynchronous gate tested a scenario the package is not for. Each is fixed and met in a new version on the seeds 111 to 120 ([gates](docs/gates.md)).
- **Open, closed in v0.41:** CrossQ was not shown faster than SAC with layer norm (about 10 %); with batch norm its gate version 3 is met.

## v0.39.0 — Checkpoints, GAIL removed

- **Done:** GAIL removed (package, example, guide). Without a gradient penalty on the discriminator, which needs second derivatives that gopher-learn will not provide, it stayed unstable across seeds. Its results stay in [docs/gates.md](docs/gates.md) and in the v0.18 section above.
- **Done:** checkpoints for ARS, every offline learner and the recurrent PPO and DQN; saving the feature and interval bandits; the experimental intrinsic value head (`pg.Config.Intrinsic`, `rnd.WrapIntrinsic`), with no gate since it was not better on the development seeds; the ope and normalization gates under method 2; the main learners' gates on linux/amd64.
- **Moved to v0.41:** `go.mod` on gopher-learn (v0.21.0, not v1.0); CrossQ with batch normalization as in the paper, and a version 3 of its gate.

## v0.40.0 — Work that needs no change in gopher-learn

Built while gopher-learn works on v1.0.

- **Done:** the categorical return distribution (C51) in `dqn`, with its own value type `dqn.Categorical` and the preset `dqn.RainbowCategorical`. Its gate, declared before the run (method 2, seeds 101 to 110, IQM ≥ 400 and 70 % of the seeds), is **met**: IQM 500 [496, 500], every seed. See [docs/dqn.md](docs/dqn.md#categorical-distribution-c51).
- **Done, experimental:** windows of recurrent DQN that start from the stored recurrent state. Correct by its tests; at delay 100 it stays at chance with and without it, so no claim is made. See [docs/temporal.md](docs/temporal.md#stored-state-experimental).
- **Done:** box actions for `async`, checked on a tracking task; no gate, and it does not learn the pendulum. See [docs/async.md](docs/async.md#box-actions-v040).
- **Done:** constraints for A2C and TRPO; several costs with a limit each in `pg` and `sac` (`env.WithCosts`, `Config.Constraints`). Tested for correctness; the gates stay those of one cost. See [docs/constraints.md](docs/constraints.md#several-costs-v040).
- **Done:** the trunk-and-head learner of DQN and `transition.Log.Append` without per-sample allocations (Rainbow 565 → 24.5 per step, same results bit for bit); the throughput did not change measurably. See [docs/performance.md](docs/performance.md#v040-the-trunk-and-head-learner-and-the-log).
- **Done:** tuned configurations for cart-pole and the grid goal, the open item of v0.31. Both gates, declared before their runs, are **met**: on cart-pole at 20,000 steps an IQM of 466 against 142 (probability of improvement 0.90 [0.70, 1.00]; one seed ends below the default), on the grid goal a success rate of 0.993 against 0.43 to 0.74. A first cart-pole search was a selection of lucky seeds and is recorded as such. See [docs/tune.md](docs/tune.md#tuned-configurations).

## v0.41.0 — gopher-learn v0.21

gopher-learn v0.21.0 delivered what this module asked for: batch gradients, batch normalization with renormalization, parameter gradients and a persistent worker pool. The gradient penalty was not built, as announced, so GAIL stays removed.

- **Done:** `go.mod` on gopher-learn v0.21.0; the results of every learner are the same bit for bit as with v0.15.
- **Done:** CrossQ with batch normalization of the critics, as in the paper (`sac.Config.BatchNorm`): one batch of (s, a) and (s′, a′), the target from the batch's statistics without a gradient, the actor on the running statistics. **Gate version 3, met:** declared before the run on the seeds 111 to 120, CrossQ reaches −200 on the pendulum in fewer steps than SAC on every seed (medians 3,500 against 5,700; 0.99 [0.97, 1.00]). See [docs/sac.md](docs/sac.md#crossq-with-batch-normalization).
- **Done:** NeuralUCB in `bandit`, with the bound on the gradient of all weights. **Gate met** (IQM 0.997 of the oracle over the last 500 rounds, every seed); over all rounds the neural-linear model earns more, reported. See [docs/bandits.md](docs/bandits.md#actions-described-by-features).
- **Done:** `export` reads `BatchNormalization`; training allocates as much on twelve processors as on one (DQN 12.6 per step instead of 77.6), held by a test. See [docs/performance.md](docs/performance.md#v041-the-worker-pool-of-gopher-learn-v021).
- **Decided:** v1.0 builds on gopher-learn v0.21.0, not v1.0 ([API review](docs/api-review.md)).

## v1.0.0 — Stable API

Released on 2026-12-28 ([release notes](CHANGELOG.md#100--2026-12-28)).

- No breaking changes without a major version, from v1.0.0 on.
- Review of every exported name and of the `Config` fields before the freeze: done in v0.38 ([API review](docs/api-review.md)); v1.0 builds on gopher-learn v0.21.0 (decided 2026-12-28).
- Experimental parts, with the open gates above, marked as such in their doc comments: done (`sac.Config.CrossQ` without `BatchNorm`, `Quantiles`, `pg.Config.GSDE`, `pg.Config.Intrinsic`, `recurrent.DQNConfig.StoredState`, package `rnd`).
- The changelog lists every breaking change since v0.1.0 with migration notes.
- The benchmark comparison of v0.15 is current. The comparison stays outside the repository.

## Not planned

- **General deep learning** (convolution, attention, an automatic differentiation for any graph). Recurrent layers come only as far as policies need them; for general deep learning use GoMLX.
- **GPUs and cgo.** gopher-reward stays pure Go and embeddable in any Go service.
- **Learning from images.** Observations are vectors of numbers; images need convolution (see above).
- **Multi-agent and model-based reinforcement learning.** Outside the focus of one agent inside one service.
