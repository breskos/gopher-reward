# Change Log
All notable changes to this project will be documented in this file.

## [0.2.0] Unreleased

Contextual bandits and off-policy evaluation. See [docs/bandits.md](docs/bandits.md) and [docs/ope.md](docs/ope.md).

### Added
- **`bandit`:** three learners with one ridge model per action, updated one record at a time: `EpsilonGreedy` (closed-form probabilities), `LinUCB` (upper confidence bound, deterministic) and `Thompson` (posterior sampling; probabilities estimated from 2000 draws and never zero). Every choice reports its probability; `Probabilities` gives the whole distribution.
- **`ope`:** off-policy evaluation of a target policy on a transition log: `IPS`, `SNIPS` and `DR` with 95 % bootstrap intervals, the effective sample size, weight clipping through `Options.MaxWeight`, and `FitRewardModel` for the reward model of DR. Invalid records are named in the error, and a target without overlap is an error.
- **`internal/linalg`:** ridge regression with Sherman-Morrison updates and the Cholesky factor of the posterior covariance for Thompson sampling.
- **Example [bandit-ope](examples/bandit-ope):** three learners on a contextual bandit, then a policy judged on a log of another without running it.

## [0.1.0] Unreleased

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
