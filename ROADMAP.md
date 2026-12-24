# Roadmap

> **Reinforcement learning in pure Go for agents that keep learning safely inside a Go service — no cgo, no GPU.**

gopher-reward does not try to compete with Stable-Baselines3, RLlib or general deep-learning libraries such as GoMLX. It focuses on agents that run inside a service: they act on states as they come in, receive rewards that may arrive much later, notice when the world changes, and put a new policy live only after it was checked on the data the old one collected. Every feature below is judged against that focus.

The networks, drift detection, evaluation and the persistence of networks come from [gopher-learn](https://github.com/breskos/gopher-learn); gopher-reward adds what is specific to reinforcement learning and does not copy code from it.

Every version comes with quality tests on the environments of v0.1.0, whose best policy is known, and with a runnable example.

Until v1.0.0 minor versions may change the API; every breaking change is listed in the [changelog](CHANGELOG.md) with migration notes. Patch versions never break the API.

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
| v0.9.0 | Developer experience | partly done: examples for the algorithms, guides, use cases with lessons done; error messages say what to do in the training and evaluation entry points, the rest of the library is open |
| v0.10.0 | DQN building blocks: dueling, n-step, noisy nets, distributional QR-DQN | done (cart-pole: noisy 500, n-step 499, dueling 425, quantiles 174 after 40,000 steps) |
| v0.11.0 | Continuous control complete: TD3 (with DDPG as a preset), recurrent PPO for continuous actions | done (pendulum: TD3 −181, DDPG −178; recurrent PPO answers the cue exactly) |
| v0.12.0 | Offline learning: behaviour cloning, CQL, IQL, BCQ, TD3+BC, continuous IQL | done |
| v0.13.0 | Action masks for PPO, DQN and discrete SAC | done |
| v0.14.0 | Export complete: recurrent layers in ONNX | done (GRU and LSTM round trip, checked by ONNX Runtime 1.19) |
| v0.15.0 | Performance: benchmarks, allocation budget, profiles | done (allocations per step down 62–74 % for SAC, TD3, DQN; the comparison with other frameworks is kept outside the repository) |
| v0.16.0 | Sample-efficient SAC variants: TQC and CrossQ | partly done: implemented and tested; the gate is not met (neither is faster than SAC) |
| v0.17.0 | Trust region and gradient-free: TRPO and ARS | done: TRPO and ARS gates met (ARS after a tuning sweep, on fresh seeds) |
| v0.18.0 | Imitation with demonstrations: GAIL | partly done: gate met on seeds 1 to 3; seed 15 of the tuning seeds fails under every setting tried |
| v0.19.0 | Goal-conditioned learning: HER | done for td3 (online hook and offline, gates met); the sac hook is not measured, dqn has no hook |
| v0.20.0 | Documentation and guides, before the release | planned, see the breakdown below |
| v1.0.0 | Stable API | planned after v0.20.0; no version is 1.0 until the breakdown is done |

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

Prerequisite in gopher-learn: training an `nn.Network` with a gradient at its outputs that the caller computes, instead of a fixed loss against a target. It is in gopher-learn master since v0.15 (`nn.Network.TrainBatchGradient`, `nn.Gradient`); gopher-reward depends on master until gopher-learn v0.15.0 is tagged. The losses of PPO, actor-critic, DQN (v0.4) and SAC (v0.7) are written here and handed to gopher-learn as that gradient; batched training on all cores, the optimizers and the persistence of the networks stay in gopher-learn.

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
- **Done:** save and load of the agent's state (`Agent.Save`, `agent.Load`): the live policy, the logged events, versions, waiting decisions and the drift detector. The bandit learners save with `bandit.Save` and `bandit.Load`.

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

- **Done:** runnable examples with their output for DQN, SAC, the agent, bandits, policy gradients, rewards and cart-pole (`examples/`, expected outputs in gopher-reward-data).
- **Done:** five use cases with known truths (pricing, churn, inventory, maintenance, HVAC): simulators, data sets, examples and measurements over several seeds in [docs/usecases.md](docs/usecases.md). They show where the methods work and where they fail.
- **Done:** guides for every algorithm in [docs/](docs/), including the use cases' lessons and the policy-gradient guide.
- **Done:** the examples of ARS, HER and GAIL (with expected outputs in gopher-reward-data), and the checks of `examplesets -check`.
- **Partly done:** error messages that say what to do. The configuration checks of `sac`, `td3`, `pg`, `dqn`, `ars`, `gail`, `her` and `eval` now name the fix. About 150 messages elsewhere (transition, ope, bandit, env, reward, agent, recurrent, export, the command) are open.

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
- **Done, changed:** CrossQ with `sac.Config.CrossQ` (no target networks). It uses layer normalization in the critics, not batch normalization, because gopher-learn has no batch normalization. Batch normalization in gopher-learn stays open.
- **Gate, not met:** the variants are not faster than SAC. On the pendulum, steps to a return of −200 over six tuning seeds (11 to 16), at 25,000 steps: with one update per step SAC 7,200, TQC 7,400, CrossQ 11,133; with four updates per step SAC 4,000, TQC 4,566, CrossQ 4,800. On the mountain car, all three solve the same three of five seeds. The numbers are in [docs/sac.md](docs/sac.md#more-updates-per-step-tuning-seeds-11-to-16). The gate test is not in the suite, because the claim it would test is negative.

## v0.17.0 — Trust region and gradient-free

- **Done:** TRPO in `pg.TRPO` with `Config.MaxKL`: conjugate gradient, a line search, a finite-difference Fisher-vector product and a critic fitted by `Epochs`. The KL of every accepted step stays under the limit; the gradients are checked against finite differences.
- **Gate met for TRPO:** cart-pole reaches 500 on seeds 1 to 3. The pendulum reaches −159 to −175 on seeds 1 to 3, but only with the reward scaled by 0.1 during training. On seeds 4 to 6, a further check gives −169, −173 and −207.
- **Done:** ARS in package `ars` for small policies, parallel over an environment pool, reproducible across worker counts, with `Rollouts` episodes per candidate and a floor on the spread of the returns (`MinSpread`). Guide: [docs/ars.md](docs/ars.md).
- **Gate met for ARS on cart-pole:** a linear policy reaches 500 on seeds 1 to 3.
- **Gate met for ARS on the pendulum, after five gate runs:** the fresh seeds 61 to 65 give −140, −131, −180, −124 and −157 (threshold −200). Before that the gate failed on three earlier seed sets, and the guide records each failure and its diagnosis: a shared start state per iteration, a step that grows when the spread shrinks, and seeds that stay on a plateau until about iteration 5,000. The tuning used seeds 11 to 16 only.

## v0.18.0 — Imitation with demonstrations

- **Done:** GAIL in `gail`: a discriminator trained on the expert's and the policy's state-action pairs, updated after every rollout of `pg.Train`; the policy is trained with TRPO or PPO on the reward −log(1 − D). Guide: [docs/gail.md](docs/gail.md).
- **Gate met:** on the pendulum, a TRPO imitator reaches the expert's return within 50 on seeds 1 to 3 (differences +7, −35 and −18).
- **Open, not solved:** GAIL is unstable across seeds. On the tuning seeds 11 to 16, six discriminator settings were tried. Seed 15 fails under every one, 326 to 1177 below its expert (return −167); the others are mostly within 50 of the expert. Clipping the logit of the discriminator did not help. Remedies that are not built: a gradient penalty (needs second derivatives, which gopher-learn does not have), more demonstrations, and a check of their coverage.

## v0.19.0 — Goal-conditioned learning

- **Done:** `envs.GoalEnv` and `envs.PointGoal`, a point that must reach a goal with a sparse reward; `her` with the future strategy, which relabels stored episodes and recomputes rewards. Guide: [docs/her.md](docs/her.md).
- **Done:** the online hook. `td3.Config.Relabel` and `sac.Config.Relabel` call `her.Hook` at the end of every episode, and the copies go into the replay buffer of the learner.
- **Gate met, online:** TD3 with the hook reaches a success rate of 0.95 to 1.00 on the gate seeds 41 to 43; without it 0.00 to 0.01. The gate test is `TestHERSolvesThePointGoalOnlineWithTheHook`.
- **Gate met, offline:** TD3 trained offline on relabelled episodes reaches 1.00 on seeds 1 to 3; without relabelling 0.00 to 0.02.
- **Open:** the sac hook is tested for its mechanics but not measured on the point goal. dqn has no hook: its replay stores n-step windows, and the point environment has continuous actions.

## v0.20.0 — Documentation and guides, before the release

This version is the release candidate of the documentation. The stable API comes with v1.0.0, after this version and its breakdown. Everything listed here is open at the time of writing.

- **Error messages:** the about 150 messages outside the training and evaluation entry points say what to do, as the configuration checks now do.
- **Examples:** runnable examples with expected outputs for TD3, offline learning, the masks and the export. ARS, HER and GAIL have them now.
- **Guides:** each guide ends with its status; the README lists every guide and example; the `Not yet` sections match the roadmap.
- **Gates re-run:** the full test suite with coverage (95 % in every package, the examples excluded), the data tests, the race detector and the allocation budgets, after the last change.
- **Open research, named in the guides:** TQC and CrossQ gate (v0.16), GAIL on seed 15 (v0.18), the sac hook on the point goal and the dqn hook (v0.19).
- **External:** batch normalization in gopher-learn (for CrossQ). The goroutine hand-offs of the batch arithmetic in gopher-learn's `nn` (for speed; see [docs/performance.md](docs/performance.md)).

## v1.0.0 — Stable API

- No breaking changes without a major version, from v1.0.0 on.
- Review of every exported name and of the `Config` fields before the freeze; experimental parts (open gates above) marked as such.
- The changelog lists every breaking change since v0.1.0 with migration notes.
- The benchmark comparison of v0.15 is current. The comparison stays outside the repository.

## Not planned

- **General deep learning** (convolution, attention, an automatic differentiation for any graph). Recurrent layers come only as far as policies need them; for general deep learning use GoMLX.
- **GPUs and cgo.** gopher-reward stays pure Go and embeddable in any Go service.
- **Learning from images.** Observations are vectors of numbers; images need convolution (see above).
- **Multi-agent and model-based reinforcement learning.** Outside the focus of one agent inside one service.
