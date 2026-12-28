# What the repository holds, and what is tested

This page is the inventory of the repository: the packages, what each one does, how many tests it has, its coverage in short mode (`go test -short -cover ./...`), and where its gates are. The examples under `examples/` are programs without tests and are not counted; their outputs are checked against the data repository (see below).

Numbers are from one run on darwin/arm64, Go 1.24. Tests counts are the `Test`, `Example` and `Fuzz` functions of a package. Coverage in short mode skips the gates and the slow training tests. The coverage target is 95 % for every package, and every package meets it.

## Packages

| Package | What it does | Tests | Coverage (short) | Guide |
| --- | --- | ---: | ---: | --- |
| `reward` (module root) | Reward functions: weighted sums of named terms, penalties, clipping, normalization, potential-based shaping | 18 | 100.0 % | [rewards](rewards.md) |
| `agent` | Online agent: decisions with probabilities, delayed rewards, drift, guarded policy swap, persistence, counts and metrics export | 43 | 99.3 % | [agents](agents.md), [metrics](metrics.md) |
| `ars` | Augmented random search; checkpoints | 23 | 99.3 % | [ars](ars.md) |
| `async` | Asynchronous actors and a learner with V-trace, discrete and box actions; policy lag and throughput | 14 | 99.0 % | [async](async.md) |
| `bandit` | Epsilon-greedy, LinUCB, Thompson sampling; shared LinUCB, a neural-linear model and NeuralUCB over action features; a bandit over an interval with an adaptive partition; saving every learner | 56 | 97.2 % | [bandits](bandits.md) |
| `cmd/gopher-reward` | Command line: `train`, `eval`, `serve`, `version` | 35 | 96.3 % | [tooling](tooling.md) |
| `dqn` | DQN with double, dueling, n-step, noisy, prioritized, quantile and categorical (C51) variants; the Rainbow presets; branching DQN; checkpoints of both; action masks on branching DQN | 105 | 95.9 % | [dqn](dqn.md), [branching](branching.md), [checkpoints](checkpoints.md) |
| `env` | Environment interface, wrappers (time limit, scaling, normalization, stacking, one or several costs of the state or the action), snapshots | 57 | 98.8 % | [environments](environments.md), [normalization](normalization.md), [constraints](constraints.md) |
| `envs` | Example environments: cart-pole, pendulum, mountain car, grid goal, point goal, sparse grid, memory, bandit, chain, dials | 66 | 97.6 % | [environments](environments.md) |
| `eval` | Evaluation of a policy over episodes | 14 | 98.0 % | [evaluation](evaluation.md) |
| `export` | ONNX export and reading of dense, GRU and LSTM networks | 23 | 95.9 % | [tooling](tooling.md) |
| `her` | Hindsight experience replay for TD3, SAC and DQN | 15 | 100.0 % | [her](her.md) |
| `metrics` | Counters, gauges, histograms, function-backed instruments; labelled counters and gauges; training gauges; registry; text exposition handler | 17 | 98.4 % | [metrics](metrics.md) |
| `offline` | Behaviour cloning, MARWIL, CQL, IQL, BCQ, continuous IQL; checkpoints | 30 | 95.6 % | [offline](offline.md) |
| `ope` | Off-policy evaluation: importance sampling, self-normalized, doubly robust, sequential DR, fitted Q evaluation | 33 | 98.5 % | [ope](ope.md) |
| `pg` | PPO, A2C, TRPO on discrete, continuous and multi-discrete actions; constraints, one or several; action masks on discrete and multi-discrete actions; state-dependent exploration (gSDE); an intrinsic value head (experimental); checkpoints | 106 | 96.1 % | [policy gradients](policy-gradients.md), [constraints](constraints.md), [checkpoints](checkpoints.md) |
| `recurrent` | GRU and LSTM policies for PPO; recurrent DQN with sequence replay, from a zero or the stored state; checkpoints | 42 | 96.5 % | [temporal](temporal.md) |
| `rnd` | Random network distillation: an exploration bonus for any learner; the bonus reported apart for an intrinsic value head | 9 | 98.5 % | [exploration](exploration.md) |
| `rollout` | Rollout buffer, generalized advantage estimation | 11 | 95.2 % | [policy gradients](policy-gradients.md) |
| `sac` | Soft actor-critic: two critics, TQC, CrossQ (layer or batch normalization), REDQ, learned temperature, discrete variant; Lagrangian constraints, one or several; checkpoints | 84 | 95.5 % | [sac](sac.md), [constraints](constraints.md), [checkpoints](checkpoints.md) |
| `space` | Discrete, Box, MultiDiscrete, MultiBinary, Dict, Tuple | 22 | 100.0 % | [spaces](spaces.md) |
| `stats` | Interquartile mean, bootstrap intervals, performance profiles, probability of improvement | 19 | 100.0 % | [stats](stats.md) |
| `td3` | TD3, DDPG, offline TD3 and TD3+BC; relabelling; checkpoints | 31 | 97.0 % | [td3](td3.md), [checkpoints](checkpoints.md) |
| `tune` | Hyperparameter search: random search and TPE, median pruning, JSON, Go code; tuned configurations for SAC, cart-pole and the grid goal with their gates | 14 | 99.2 % | [tune](tune.md) |
| `transition` | Transition log with sampling and checkpoint state | 27 | 96.1 % | [transitions](transitions.md) |

Internal packages:

| Package | What it does | Tests | Coverage (short) |
| --- | --- | ---: | ---: |
| `internal/gate` | Confirmation seeds, the pass rule of the gates, the probability of improvement, reports, the episode recorder | 13 | 99.0 % |
| `internal/formattest` | Stored files of the saved formats and their read tests (`-update-formats`) | 3 | 97.6 % |
| `internal/lagrange` | PID controller of the Lagrange multiplier, shared by `pg` and `sac` | 8 | 100.0 % |
| `internal/usecase` | The five use cases with known truths | 36 | 96.0 % |
| `internal/datagen` | Generation of the data sets of gopher-reward-data | 17 | 97.2 % |
| `internal/datatest` | Checks of the data sets (tests only) | 23 | no statements |
| `internal/budget`, `infer`, `linalg`, `mask`, `must`, `sumtree` | Allocation budgets, inference cache, linear algebra, action masks, invariants, sum tree | 2 to 7 each | 96.8 to 100.0 % |
| `internal/cmd/examplesets`, `gendata` | Commands that run the examples and write the data sets | 6 and 3 | 100.0 % |

## Gates

A gate is a declared check with a threshold fixed before the run; the method and the result of every gate, met or not, are in [gates](gates.md). In short:

| Version | Gate | Status |
| --- | --- | --- |
| v0.22 | OPE: the chain gate | met; version 2 met under method 2 (PDIS at the margin) |
| v0.23 | Normalization: scaling gate | version 1 first clause not met (the premise was wrong); version 2 with unequal scales met (method 2) |
| v0.23 | Normalization: shifted-input gate | met |
| v0.24 | Checkpoints: exact resume for pg, dqn (also branching), sac, td3 | met |
| v0.25 | Constrained PPO, v3 (final policy, seeds 111 to 120) | met |
| v0.25 | Constrained PPO, v2 (training episodes) | cost met; return not met |
| v0.25 | Constrained SAC, v2 (binding torque limit) | met |
| v0.26 | Branching DQN on the dials | met |
| v0.26 | PPO on multi-discrete actions | met |
| v0.27 | Rainbow on cart-pole, v2 | met at the margin (IQM 457, 70 % of seeds) |
| v0.27 | Rainbow against its single improvements | met (prioritized replay alone is as good) |
| v0.28 | MARWIL over cloning | met |
| v0.29 | REDQ faster than SAC | met (median 3,100 against 5,200 steps) |
| v0.30 | Asynchronous learner, four actors | version 1 not met (the wrong scenario); version 2 met (4.05 times the throughput with slow steps, as good as one actor) |
| v0.31 | TPE on a toy objective; tuned SAC against the default | met; met |
| v0.32 | Shared LinUCB; neural-linear bandit | met; met |
| v0.33 | Interval bandit against a fixed grid | met |
| v0.35 | Recurrent DQN on the delayed cue | met |
| v0.36 | RND on the sparse grid | version 1: first clause met, the comparison not; version 2 with `DecaySteps` met at the margin |
| v0.37 | gSDE on the pendulum | met; the default Gaussian is better, reported |
| v0.40 | Categorical Rainbow (C51) on cart-pole | met (IQM 500, every seed) |
| v0.40 | Tuned grid-goal configuration against the default | met (IQM 0.993 against 0.43 to 0.74; every seed) |
| v0.40 | Tuned cart-pole configuration against the default | met (0.90 [0.70, 1.00]; IQM 466 against 142; one seed below the default) |
| v0.41 | NeuralUCB on the bump task | met (IQM 0.997, every seed) |
| v0.41 | TRPO on the unscaled pendulum, version 2 (400,000 steps) | met (IQM −154, every seed) |
| v0.41 | CrossQ with batch normalization faster than SAC, version 3 | met (0.99 [0.97, 1.00], every seed) |
| method 2 | PPO, A2C, TRPO (two tasks), observation offset, DQN, `KeepBest`, branching DQN, TD3, DDPG, SAC | met (DQN at the margin) |
| method 2 | CrossQ faster than SAC | version 2 (layer norm) not met (0.74 [0.48, 0.95]); version 3 (batch norm, v0.41, seeds 111 to 120) met (0.99 [0.97, 1.00], every seed) |
| method 2 | HER, ARS | HER (four gates) and ARS on the pendulum met; ARS on cart-pole not met in version 2 (a bug, fixed), met in version 3 on the seeds 111 to 120 |

## Test kinds

- **Unit tests:** the functions, their error paths and their edge cases; most packages have one file per concern.
- **Gradient checks:** the analytic gradients of the policy losses against finite differences (`pg` for discrete, multi-discrete and Gaussian heads, TRPO's KL; `recurrent`).
- **Exact-resume tests:** a resumed run must give the same steps, updates, returns and network outputs as the uninterrupted run (`pg`, `dqn`, branching DQN, `sac`, `td3`).
- **Mutation checks:** a deliberate fault (a random source or a counter not restored, the sign of a penalty term flipped) must make the test fail; done by hand for the resume tests and the conservative penalty of `td3`, recorded in the guides.
- **Corruption tests:** one field of a valid checkpoint is changed at a time; each change must be refused (`pg`, `dqn`, `sac`, `td3`).
- **Fuzz test:** the reader of saved transition logs (`transition`). The checkpoint readers have corruption tests instead.
- **Allocation budgets:** the hot paths of the algorithms and the agent have allocation budgets (`budget_test.go`), see [performance](performance.md).
- **Race detector:** `go test -race -short ./...` passes; the agent's metrics and the metrics package are tested with many goroutines.
- **Examples:** `go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples` runs all 23 examples and compares their output with the stored output, byte for byte; all are the same. This check is not in the CI, because it needs the data repository and about 13 minutes.
- **Gates:** trained policies against a threshold; skipped under `-short`.

## Not counted here

- The examples (`examples/…`): programs, no tests.
