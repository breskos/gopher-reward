# gopher-reward

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-reward.svg)](https://pkg.go.dev/github.com/breskos/gopher-reward)
[![CI](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Reinforcement learning in pure Go, with no dependencies outside the standard library and [gopher-learn](https://github.com/breskos/gopher-learn): agents that run inside your Go service, act on states as they come in, learn from rewards that arrive later, notice when the world changes and put a new policy live only after it was checked on the data the old one collected. gopher-reward does not compete with Stable-Baselines3, RLlib or GoMLX: no GPUs, no learning from images, but small policies that adapt safely in production and are easy to embed.

> **Status:** early. Nothing is released yet; the [roadmap](ROADMAP.md) describes what each version adds.

## Planned

- Environments and spaces for discrete and continuous observations and actions, with seeded environments for tests whose best policy is known
- Reward functions as tested building blocks: weighted terms you can inspect, penalties for limits, normalization and shaping that does not change the best policy
- A log of transitions that is safe for concurrent use, with the probability of every action, for training and for checking new policies
- Contextual bandits (epsilon-greedy, LinUCB, Thompson sampling) for actions that change only the next reward
- Off-policy evaluation (inverse propensity scoring, self-normalized and doubly robust estimates) to judge a new policy on logged data before it goes live
- Policy gradients: advantage actor-critic and PPO with generalized advantage estimation and an entropy bonus for exploration
- DQN and Double DQN with a replay buffer, soft actor-critic for continuous actions
- Agents in production: actions and delayed rewards by event ID, training in the background, drift detection on the reward that starts fine-tuning, a guardrail with versions and rollback
- Stacked states and recurrent policies (GRU, LSTM) for decisions that depend on the past
- ONNX export of policies and a `gopher-reward` command

## Relation to gopher-learn

gopher-learn is machine learning for tabular data and streams; gopher-reward builds on it for decisions. Networks, optimizers, drift detection (ADWIN, Page-Hinkley), evaluation and the persistence of networks come from gopher-learn and are imported, not copied.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): ground rules, development, CI and the conventions for branches and commits. Releases follow [RELEASING.md](RELEASING.md).

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
