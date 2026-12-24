# gopher-reward

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-reward.svg)](https://pkg.go.dev/github.com/breskos/gopher-reward)
[![CI](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Reinforcement learning in pure Go, with no dependencies outside the standard library and [gopher-learn](https://github.com/breskos/gopher-learn): agents that run inside your Go service, act on states as they come in, learn from rewards that arrive later, notice when the world changes and put a new policy live only after it was checked on the data the old one collected. gopher-reward does not compete with Stable-Baselines3, RLlib or GoMLX: no GPUs, no learning from images, but small policies that adapt safely in production and are easy to embed.

> **Status:** early. Versions v0.1.0 (environments, rewards and transitions), v0.2.0 (bandits and off-policy evaluation), v0.3.0 (policy gradients) and v0.4.0 (DQN) and v0.5.0 (agents in production) and v0.6.0 (temporal context) and v0.7.0 (SAC) and v0.8.0 (tooling) are in progress, and v0.9.0 to v0.19.0 (developer experience, value-based and continuous control, offline learning, masks, export, performance, SAC variants, trust regions, imitation, goals) are in progress too; v0.20.0 is the release candidate of the documentation. Nothing is released yet, and v1.0.0 (the stable API) waits for that candidate. The [roadmap](ROADMAP.md) describes what each version adds and the [changelog](CHANGELOG.md) what has changed.

## Features in v0.8.0

- **Use cases with known truths:** pricing, churn, inventory, maintenance and HVAC, each with a simulator whose optimum is known exactly or on a fine grid, a data set in gopher-reward-data, an example and a measurement over several seeds. They show where the methods work and where they fail. [Guide](docs/usecases.md)
- **Command:** `gopher-reward eval` estimates a saved bandit policy offline; `gopher-reward serve` runs an agent over HTTP. ONNX export of networks. [Guide](docs/tooling.md)

## Features in v0.7.0

- **Soft actor-critic:** `sac` for continuous actions, with two critics, a squashed Gaussian policy and a learned entropy temperature. The pendulum is the test problem. [Guide](docs/sac.md)

## Features in v0.6.0

- **Stacked observations:** `env.Stack` gives a policy the last k observations. [Guide](docs/temporal.md)

## Features in v0.5.0

- **Agents in production:** `agent` serves decisions with event IDs, learns from the rewards that arrive later, detects drift with ADWIN, retrains in the background and swaps in a new policy only when a guardrail on held-out data says it is better. Versions and rollback. Exploration limits (`MinProbability`) are in. [Guide](docs/agents.md)

## Features in v0.4.0

- **Deep Q-learning:** DQN and Double DQN with a replay buffer that is safe for concurrent use, a target network and the Huber loss. Not yet robust across seeds: cart-pole is solved for about half of the seeds tested. [Guide](docs/dqn.md)

## Features in v0.3.0

- **Imitation with demonstrations:** GAIL in `gail`: a discriminator learns the expert's state-action pairs and the policy, trained with TRPO or PPO, is rewarded by how expert-like its pairs look. The pendulum policy reaches the expert's return within 50 on three seeds, but GAIL is unstable across seeds (seed 15 of the tuning seeds fails). [Guide](docs/gail.md)
- **Goal-conditioned learning:** `envs.GoalEnv` (a continuous point and a discrete grid) and hindsight experience replay in `her`: episodes are relabelled with goals reached later, so a sparse reward gives a signal. TD3, SAC and DQN learn their goals online with the `Relabel` hook; TD3 also learns offline from relabelled episodes. [Guide](docs/her.md)
- **Trust-region and gradient-free policies:** TRPO in `pg` with a KL limit and a line search, and augmented random search in `ars` for small policies, parallel over an environment pool. Cart-pole is solved by both; the pendulum is solved by ARS with 12,000 iterations and 8 rollouts per candidate, and by TRPO only with the reward scaled by 0.1 (unscaled, three of five fresh seeds miss the threshold). [Guide](docs/policy-gradients.md) and [ARS](docs/ars.md)
- **Policy gradients:** PPO and advantage actor-critic for discrete actions, with generalized advantage estimation, a clipped objective, an entropy bonus with a schedule and an early stop at a target KL divergence. The networks come from [gopher-learn](https://github.com/breskos/gopher-learn). Cart-pole is solved by PPO in 100,000 steps. [Guide](docs/policy-gradients.md)

## Features in v0.2.0

- **Contextual bandits:** epsilon-greedy, LinUCB and Thompson sampling with linear models that learn one record at a time; every choice reports the probability it was made with. [Guide](docs/bandits.md)
- **Off-policy evaluation:** judge a new policy on logged data before it goes live: inverse propensity scoring, self-normalized and doubly robust estimates with bootstrap intervals and the effective sample size. [Guide](docs/ope.md)

## Features in v0.1.0

- **Spaces and environments:** `Discrete` and `Box` spaces; the `Env` interface with `Reset` and `Step`; wrappers for a time limit, scaled observations and scaled rewards. [Guide](docs/environments.md)
- **Test environments with a known best policy:** cart-pole, multi-armed and contextual bandits, a bandit whose reward drifts at a known step, and a chain with a delayed reward. All are seeded: the same seed gives the same episodes, bit for bit. [Guide](docs/environments.md)
- **Reward functions as tested building blocks:** weighted sums of named terms that show their breakdown, penalties for limits and forbidden actions, clipping, running normalization and potential-based shaping, which does not change which policy is best. [Guide](docs/rewards.md)
- **A log of transitions:** each transition keeps the probability of its action; the log is bounded, safe for concurrent use and saved as versioned, validated JSON. [Guide](docs/transitions.md)
- **Evaluation:** run a policy for episodes and get returns, lengths and a running mean, record the steps as transitions, and measure the prequential reward of a stream. [Guide](docs/evaluation.md)

## Quick start

```go
e, err := envs.NewCartPole(nil) // nil: the default reward, 1 per step
if err != nil {
	return err
}

balance := func(obs []float64) []float64 { // push towards the side the pole leans to
	if obs[2]+0.5*obs[3] > 0 {
		return []float64{1}
	}
	return []float64{0}
}

steps, _ := transition.NewLog(50000)
s, err := eval.Run(ctx, e, balance, eval.Config{Episodes: 100, Seed: 1, Log: steps})
if err != nil {
	return err
}
fmt.Println(s.MeanReturn) // 500: the pole stays up for the full episode
```

Rewards are built from parts and passed to any environment:

```go
sum, _ := reward.NewSum(
	reward.Term{Name: "goal", Weight: 10, Reward: goal},
	reward.Term{Name: "step", Weight: 1, Reward: stepCost},
)
shaped, _ := reward.NewShaping(sum, distance, 0.95) // same best policy, faster learning
chain, _ := envs.NewChain(6, shaped)
```

## Planned

- Prioritized replay for DQN
- Gaussian policies for continuous actions (with the continuous control work of v0.7)
- DQN and Double DQN with a replay buffer, soft actor-critic for continuous actions
- Agents in production: actions and delayed rewards by event ID, training in the background, drift detection on the reward that starts fine-tuning, a guardrail with versions and rollback
- Stacked states and recurrent policies (GRU, LSTM) for decisions that depend on the past
- ONNX export of policies and a `gopher-reward` command

## Examples

The [examples](examples) need no data files: [cart-pole](examples/cartpole) compares a random and a balancing policy, [reward-shaping](examples/reward-shaping) builds a reward from parts and shows its terms, [bandit-ope](examples/bandit-ope) learns a contextual bandit and judges a policy on a log.

## Relation to gopher-learn

gopher-learn is machine learning for tabular data and streams; gopher-reward builds on it for decisions. Networks, optimizers, drift detection (ADWIN, Page-Hinkley), evaluation and the persistence of networks come from gopher-learn and are imported, not copied. v0.1.0 needs nothing from gopher-learn yet.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): ground rules, development, CI and the conventions for branches and commits. Releases follow [RELEASING.md](RELEASING.md).

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
