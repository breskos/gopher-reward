# What the repository holds, and what is tested

This page is the inventory of the repository at the state of the last merged work: the packages, what each one does, how many tests it has, its coverage in short mode (`go test -short -cover ./...`), and which gates it carries. The examples under `examples/` are programs without tests and are not counted. The coverage target is 95 % for every package; the packages below it are named.

Numbers are from one run on darwin/arm64, Go 1.24. Coverage in short mode skips the gates and the slow training tests; a gate is a test that trains a policy and checks a result (see the guides).

## Packages

| Package | What it does | Tests | Coverage (short) | Guide |
| --- | --- | ---: | ---: | --- |
| `agent` | Online agent: decisions with probabilities, delayed rewards, drift, guarded policy swap, persistence | 32 | 99.2 % | [agents](agents.md) |
| `ars` | Augmented random search | 17 | 99.5 % | [ars](ars.md) |
| `bandit` | Epsilon-greedy, LinUCB, Thompson sampling | 28 | 96.8 % | [bandits](bandits.md) |
| `cmd/gopher-reward` | Command line: `eval`, `serve` and the example commands | 33 | 93.1 % | [tooling](tooling.md) |
| `dqn` | DQN with double, dueling, n-step, noisy, prioritized and quantile variants; checkpoints; branching DQN; Rainbow preset | 67 (+ branching, Rainbow tests) | 92.2 % | [dqn](dqn.md), [branching](branching.md), [checkpoints](checkpoints.md) |
| `env` | Environment interface, wrappers (time limit, scaling, normalization, stacking, cost), snapshots | 52 | 98.6 % | [environments](environments.md), [normalization](normalization.md), [constraints](constraints.md), [checkpoints](checkpoints.md) |
| `envs` | Example environments: cart-pole, pendulum, mountain car, grid goal, memory, bandit, chain, dials | 64 | 94.4 % | [environments](environments.md) |
| `eval` | Evaluation of a policy over episodes | 14 | 98.0 % | [evaluation](evaluation.md) |
| `export` | ONNX export of dense, GRU and LSTM networks | 21 | 95.9 % | [tooling](tooling.md) |
| `gail` | Generative adversarial imitation learning | 12 | 96.4 % | [gail](gail.md) |
| `her` | Hindsight experience replay for TD3, SAC and DQN | 15 | 100.0 % | [her](her.md) |
| `metrics` | Counters, gauges, histograms; registry; text exposition handler | 9 | 97.2 % | [metrics](metrics.md) |
| `offline` | Behaviour cloning, CQL, IQL, BCQ, TD3+BC (offline) | 18 | 96.1 % | [offline](offline.md) |
| `ope` | Off-policy evaluation: importance sampling, self-normalized, sequential DR, fitted Q evaluation | 33 | 98.5 % | [ope](ope.md) |
| `pg` | PPO, A2C, TRPO; constrained PPO; checkpoints; observation normalization | 67 | 94.9 % | [policy-gradients](policy-gradients.md), [constraints](constraints.md), [checkpoints](checkpoints.md) |
| `recurrent` | GRU and LSTM policies for PPO | 18 | 83.9 % | [temporal](temporal.md) |
| `rollout` | Rollout buffer, generalized advantage estimation | 11 | 95.2 % | [policy-gradients](policy-gradients.md) |
| `sac` | Soft actor-critic: two critics, TQC, CrossQ, learned temperature, discrete variant; checkpoints; Lagrangian constraint | 59 (+ constraint tests) | 93.2 % | [sac](sac.md), [constraints](constraints.md), [checkpoints](checkpoints.md) |
| `space` | Discrete, Box, MultiDiscrete, MultiBinary, Dict, Tuple | 21 | 100.0 % | [spaces](spaces.md) |
| `stats` | Interquartile mean, bootstrap intervals, performance profiles | 19 | 100.0 % | [stats](stats.md) |
| `td3` | TD3, DDPG, offline TD3 and TD3+BC; relabelling; checkpoints | 25 | 82.8 % | [td3](td3.md), [checkpoints](checkpoints.md) |
| `transition` | Transition log with sampling and checkpoint state | 23 | 95.9 % | [transitions](transitions.md) |
| `internal/*` | Shared helpers: masks, linear algebra, inference cache, budgets, data generation, command helpers | 2 to 33 per package | 0 to 100 % (`internal/usecase` 86.7 %, `internal/datagen` 93.4 %) | — |

Packages below 95 % in short mode: `recurrent` (83.9 %), `td3` (82.8 %), `usecase` (86.7 %), `dqn` (92.2 %), `sac` (93.2 %), `cmd/gopher-reward` (93.1 %), `internal/datagen` (93.4 %), `envs` (94.4 %), `pg` (94.9 %). The first two have older, untested paths; the others are close.

## Gates

A gate is a declared check with a threshold fixed before the run. The gates in the repository, with their status:

| Version | Gate | Status |
| --- | --- | --- |
| v0.22 | OPE: the chain gate | met |
| v0.23 | Normalization: scaling gate, first clause | not met (documented) |
| v0.23 | Normalization: shifted-input gate | met |
| v0.24 | Checkpoints: exact resume for pg, dqn, sac, td3 | met |
| v0.25 | Constrained PPO: cost clause; return clause | cost met; return not met |
| v0.25 | Constrained SAC: see the constraints guide | see the guide |
| v0.26 | Branching DQN on the dials environment | met |
| v0.27 | Rainbow on cart-pole, seeds 1 to 3 | see the guide |

The full status is in the [roadmap](../ROADMAP.md) and in the table at the top of the [README](../README.md).

## Test kinds

- **Unit tests:** the functions, their error paths and their edge cases; most packages have one file per concern.
- **Exact-resume tests:** a resumed run must give the same steps, updates, returns and network outputs as the uninterrupted run (`pg`, `dqn`, `sac`, `td3`). A mutation check makes the test fail when a random source or a counter is not restored.
- **Corruption tests:** one field of a valid checkpoint is changed at a time; each change must be refused (`dqn`, `sac`, `td3`).
- **Allocation budgets:** the hot paths of the algorithms have allocation budgets (`budget_test.go`), see [performance](performance.md).
- **Race detector:** the metrics package is run with `-race`, including many goroutines that update and render at once.
- **Gates:** trained policies against a threshold; skipped under `-short`.

## Not counted here

- The examples (`examples/…`): programs, no tests.
- Versions v0.28 to v0.33 and v0.35 to v0.37 and the rest of v0.26 and v0.27: not built yet; see the roadmap.
