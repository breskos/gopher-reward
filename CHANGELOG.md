# Change Log
All notable changes to this project will be documented in this file.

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
