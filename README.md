# gopher-reward

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-reward.svg)](https://pkg.go.dev/github.com/breskos/gopher-reward)
[![CI](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

**Reinforcement learning for decisions inside Go services.** Pure Go, no cgo, no GPU, no Python process. The policies are small networks you can embed, save, check and export.

> **Status:** early. Versions v0.1.0 to v0.19.0 are in place, v0.20.0 is the release candidate of the documentation, and v0.21.0 to v0.37.0 are planned before the stable API. Nothing is released yet, and v1.0.0 waits for those versions and the API review. The [roadmap](ROADMAP.md) describes what each version adds and the [changelog](CHANGELOG.md) what has changed.

## What it is for

gopher-reward builds agents that a Go service runs itself. Such an agent:

- **decides on each request**: it gets a state, returns an action and the probability it chose it with, and records an event ID;
- **learns from outcomes that arrive later**: a reward can come minutes or days after the decision, and the agent matches it to the event;
- **notices when the world changes**: a drift detector watches the rewards and retrains only on what came after the change;
- **changes its policy only after a check**: a new policy goes live only when its estimated value on the data the old policy collected is better, with a stated confidence; versions and rollback are part of the library.

The same library also covers the steps before and around that: estimating a policy on logged data before it runs, learning from logs without touching the live system, and judging an algorithm on several seeds before anyone believes it.

## Who it is for

| You are | You want | Start with |
| --- | --- | --- |
| A backend developer with a decision in your service (price, offer, ranking, slot, rate limit, schedule) | A decision that improves from its outcomes, runs in your process and does not break when the world changes | [Agents in production](docs/agents.md), [use cases](docs/usecases.md) |
| A data or ML engineer with logs and no live experiments yet | Learning and evaluation from the logs, before a policy goes live | [Offline learning](docs/offline.md), [Off-policy evaluation](docs/ope.md) |
| An operator of such agents | Versions, rollback, drift alerts and metrics you can scrape | [Agents in production](docs/agents.md), [Tooling](docs/tooling.md) |
| A researcher or teacher who wants small, reproducible RL | Seeded runs that repeat bit for bit, environments with a known best policy | [Environments](docs/environments.md), [Evaluation](docs/evaluation.md) |

## What it is not for

- Learning from images, video or Atari-style inputs. Observations are vectors of numbers.
- Large training runs on clusters or GPUs.
- Several agents that act together or against each other.
- Model-based learning with learned world models of images.

These are listed in [IDEAS.md](IDEAS.md) with the reason and what would have to change. The ideas that could still be built are listed there too.

## Start here

1. [Quick start](#quick-start) below runs a policy on cart-pole in a few lines.
2. [Agents in production](docs/agents.md) shows the service loop: act, reward later, drift, guardrail.
3. [Use cases](docs/usecases.md) shows five decision problems with a known best policy: pricing, churn, inventory, maintenance and HVAC.
4. [Examples](examples) are runnable programs, each with its expected output in the data repository.

## Features

### Agents in production

- `agent`: actions with probabilities and event IDs, rewards attached later, expiry of rewards that never arrive, training in the background, a guardrail with versions and rollback, a floor on exploration (`MinProbability`), save and load of the whole state. [Guide](docs/agents.md)
- Drift detection with ADWIN on the rewards; retraining after a change uses only the events since the change. [Guide](docs/agents.md)
- Bandits that learn one record at a time: epsilon-greedy, LinUCB and Thompson sampling, with the probability of every choice. [Guide](docs/bandits.md)

### Judging an algorithm

- Results across tasks and seeds: interquartile mean, stratified bootstrap intervals, performance profiles, probability of improvement and the optimality gap, in package `stats`. [Guide](docs/stats.md)

### Estimating before deployment

- Off-policy evaluation on logged data: inverse propensity, self-normalized and doubly robust estimates with bootstrap intervals and the effective sample size. For episodes, per-decision importance sampling, a sequential doubly robust estimate and fitted Q evaluation. [Guide](docs/ope.md)
- Command `gopher-reward eval` estimates a saved bandit policy on a CSV log. [Guide](docs/tooling.md)

### Learning from logs

- Behaviour cloning, CQL, IQL, BCQ, TD3+BC and continuous IQL, all learning from transitions with their probabilities. [Guide](docs/offline.md)
- Action masks for every learner, so a forbidden action is never chosen. [Guide](docs/masks.md)

### Learning from interaction

- **Discrete and continuous control:** PPO, A2C, TRPO and augmented random search (ARS); SAC with TQC and CrossQ; TD3 and DDPG; DQN with double, dueling, n-step, noisy, prioritized and quantile variants. [Policy gradients](docs/policy-gradients.md), [ARS](docs/ars.md), [SAC](docs/sac.md), [TD3](docs/td3.md), [DQN](docs/dqn.md)
- **Memory:** stacked observations (`env.Stack`) and recurrent PPO with GRU and LSTM layers. [Guide](docs/temporal.md)
- **Goals:** hindsight experience replay for TD3, SAC and DQN, online and offline. [Guide](docs/her.md)
- **Imitation:** GAIL with TRPO or PPO. [Guide](docs/gail.md)

### Rewards and environments

- Rewards built from named, logged terms; penalties for limits; shaping that keeps the best policy. [Guide](docs/rewards.md)
- Environments with a known best policy for tests, and seeded: the same seed gives the same episodes, bit for bit. [Guide](docs/environments.md)
- Observation normalization with running statistics that are saved with the policy and frozen for serving. [Guide](docs/normalization.md)
- Checkpoints of policy-gradient runs (PPO, A2C, TRPO): interrupted training resumes bit for bit, with the networks, the optimizers and the episode in progress. [Guide](docs/checkpoints.md)
- Structured spaces: multi-discrete and multi-binary values, and dictionary and tuple spaces with one-hot encoding. [Guide](docs/spaces.md). Algorithms train on them once v0.26 is complete.
- Constrained PPO: a cost per step next to the reward, and a limit on the mean cost per episode learned with a Lagrange multiplier. [Guide](docs/constraints.md)

### Tooling and interop

- Networks are saved in the gopher-learn format and exported to ONNX: dense networks, GRU and LSTM layers. [Guide](docs/tooling.md)
- Command `gopher-reward serve` runs an agent over HTTP. [Guide](docs/tooling.md)

### Performance

- Allocation budgets for the hot paths of every algorithm, benchmarks, and profiles. [Performance](docs/performance.md)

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

## Examples

The [examples](examples) need no data files to run. Some show a feature in a few lines, for example [cart-pole](examples/cartpole), [reward shaping](examples/reward-shaping) and [bandit off-policy evaluation](examples/bandit-ope). Each algorithm has its own example, with its expected output in [gopher-reward-data](https://github.com/breskos/gopher-reward-data).

## Relation to gopher-learn

gopher-learn is machine learning for tabular data and streams; gopher-reward builds on it for decisions. Networks, optimizers, drift detection (ADWIN, Page-Hinkley), evaluation and the persistence of networks come from gopher-learn and are imported, not copied.

## Roadmap and ideas

- [ROADMAP.md](ROADMAP.md): the versions, their goals and their gates.
- [IDEAS.md](IDEAS.md): what could be built next, what is not planned, and the longer directions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): ground rules, development, CI and the conventions for branches and commits. Releases follow [RELEASING.md](RELEASING.md).

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
