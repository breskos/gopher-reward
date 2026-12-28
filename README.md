# gopher-reward

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-reward.svg)](https://pkg.go.dev/github.com/breskos/gopher-reward)
[![CI](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-reward/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

<img src="https://breskos.com/wp-content/uploads/2026/11/gopher.png" alt="The gopher logo of gopher-learn" width="100" height="100">

**Reinforcement learning for decisions inside Go services.** Pure Go, no cgo, no GPU, no Python process. The policies are small networks you can embed, save, check and export.

> **Status:** v1.0.0, the first release, with a stable API (2026-12-28). It builds on gopher-learn v0.21.0 and Go 1.24 or later. Every learning claim is backed by a gate whose result, met or not, is listed in [docs/gates.md](docs/gates.md); [docs/open-items.md](docs/open-items.md) lists the known limits and what comes next. The [roadmap](ROADMAP.md) says what works today and what does not, and describes each version; [CHANGELOG.md](CHANGELOG.md) says what has changed, and [docs/inventory.md](docs/inventory.md) lists every package with its tests and coverage.

### What works today, and what does not yet

The status of every area, with its gate results and its known limits, is in the [roadmap](ROADMAP.md#status-what-works-today-and-what-does-not-yet), together with every version, its goal and its gate.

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
| A researcher or teacher who wants small, reproducible RL | Seeded runs that repeat bit for bit on the same platform, environments with a known best policy | [Environments](docs/environments.md), [Evaluation](docs/evaluation.md) |

## What it is not for

- Learning from images, video or Atari-style inputs. Observations are vectors of numbers.
- Large training runs on clusters or GPUs.
- Several agents that act together or against each other.
- Model-based learning with learned world models of images.

These are listed in [IDEAS.md](IDEAS.md) with the reason and what would have to change. The ideas that could still be built are listed there too.

## Install

```bash
go get github.com/breskos/gopher-reward@v1.0.0
```

The module needs Go 1.24 or later and has one dependency, [gopher-learn](https://github.com/breskos/gopher-learn) (v0.21.0). It builds without cgo, for 32-bit platforms and for WebAssembly. The command line tool:

```bash
go install github.com/breskos/gopher-reward/cmd/gopher-reward@v1.0.0
gopher-reward version
```

## Stability

From v1.0.0 on, gopher-reward follows [semantic versioning](https://semver.org): a minor or patch version does not break the exported API of any package outside `internal/`, and every saved format (agents, checkpoints, statistics, logs, ONNX) that v1.0.0 writes stays readable by later 1.x versions. What may change in a minor version is behaviour that is not part of the API: the numbers a learner reaches, its defaults where a guide says they are being tuned, and the experimental options, which are marked as such in their doc comments (`sac.Config.CrossQ` without `BatchNorm`, `sac.Config.Quantiles`, `pg.Config.GSDE`, `pg.Config.Intrinsic`, the package `rnd`, `recurrent.DQNConfig.StoredState`). Their API stays; their claims are not backed by a met gate.

The networks of the API are `*nn.Network` from gopher-learn v0.21.0. A breaking change there would need a new major version here; the [API review](docs/api-review.md#1-types-of-gopher-learn-in-the-public-api-decide-before-10) records that this risk is accepted.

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
- Bandits over candidates described by features (a shared LinUCB, a neural-linear model and NeuralUCB) and over a number in an interval, with an adaptive partition and the density of every choice. [Features](docs/bandits.md#actions-described-by-features), [interval](docs/bandits.md#actions-in-an-interval)

### Judging an algorithm

- Results across tasks and seeds: interquartile mean, stratified bootstrap intervals, performance profiles, probability of improvement and the optimality gap, in package `stats`. [Guide](docs/stats.md)

### Estimating before deployment

- Off-policy evaluation on logged data: inverse propensity, self-normalized and doubly robust estimates with bootstrap intervals and the effective sample size. For episodes, per-decision importance sampling, a sequential doubly robust estimate and fitted Q evaluation. [Guide](docs/ope.md)
- Command `gopher-reward eval` estimates a saved bandit policy on a CSV log. [Guide](docs/tooling.md)

### Learning from logs

- Behaviour cloning, advantage-weighted cloning (MARWIL), CQL, IQL, BCQ, TD3+BC and continuous IQL, all learning from transitions with their probabilities. [Guide](docs/offline.md)
- Action masks for every learner, so a forbidden action is never chosen. [Guide](docs/masks.md)

### Learning from interaction

- **Discrete and continuous control:** PPO, A2C, TRPO and augmented random search (ARS); SAC with TQC, CrossQ (with batch normalization as in the paper) and REDQ; TD3 and DDPG; DQN with double, dueling, n-step, noisy, prioritized and quantile variants. [Policy gradients](docs/policy-gradients.md), [ARS](docs/ars.md), [SAC](docs/sac.md), [TD3](docs/td3.md), [DQN](docs/dqn.md)
- **Memory:** stacked observations (`env.Stack`), recurrent PPO and recurrent DQN with sequence replay, with GRU and LSTM layers. [Guide](docs/temporal.md)
- **Exploration:** state-dependent noise (gSDE) for PPO and A2C, and a novelty bonus by random network distillation for any learner. [Guide](docs/exploration.md)
- **Asynchronous actors** with a V-trace learner, which report their policy lag and throughput. [Guide](docs/async.md)
- **Goals:** hindsight experience replay for TD3, SAC and DQN, online and offline. [Guide](docs/her.md)

### Rewards and environments

- Rewards built from named, logged terms; penalties for limits; shaping that keeps the best policy. [Guide](docs/rewards.md)
- Environments with a known best policy for tests, and seeded: the same seed gives the same episodes, bit for bit. [Guide](docs/environments.md)
- Observation normalization with running statistics that are saved with the policy and frozen for serving. [Guide](docs/normalization.md)
- Checkpoints of PPO, A2C, TRPO, DQN, SAC, TD3, ARS, the offline learners and the recurrent PPO and DQN: interrupted training resumes bit for bit, with the networks, the optimizers, the replay log and the episode in progress. [Guide](docs/checkpoints.md)
- Structured spaces: multi-discrete and multi-binary values, and dictionary and tuple spaces with one-hot encoding. [Guide](docs/spaces.md). Branching DQN and PPO, A2C and TRPO train on multi-discrete actions. [Branching](docs/branching.md), [policy gradients](docs/policy-gradients.md#multi-discrete-actions)
- Constrained learning: costs per step next to the reward, and a limit on the mean cost per episode for each, kept by a Lagrange multiplier with a PID controller, for PPO, A2C, TRPO and SAC. [Guide](docs/constraints.md)
- Rainbow as one configuration: `dqn.Rainbow()`, and `dqn.RainbowCategorical` with the categorical return distribution (C51). [Guide](docs/dqn.md)

### Tooling and interop

- Networks are saved in the gopher-learn format and exported to ONNX: dense networks, GRU and LSTM layers. [Guide](docs/tooling.md)
- Command `gopher-reward serve` runs an agent over HTTP. [Guide](docs/tooling.md)

- Metrics without dependencies: counters, gauges and histograms in a registry, with a handler in the text exposition format; `agent.RegisterMetrics` exports what an agent did. [Guide](docs/metrics.md)

### Tuning

- Hyperparameter search without dependencies: random search and a tree-structured Parzen estimator, median pruning, trials in parallel and reproducible, results as JSON and the best configuration as Go code. [Guide](docs/tune.md)

### Performance

- Allocation budgets for the hot paths of every algorithm, benchmarks, and profiles. [Performance](docs/performance.md)

## How it works, in pictures

Pictures of the parts that are easiest to get wrong. The text of each guide has the details and the tests that check them.

![An agent in a service](docs/img/agent-loop.svg)

The service asks for an action, gets a probability and an ID with it, and reports the reward later. Retraining runs on the log, and a candidate replaces the live policy only when its estimated value on held-out events is better. [Agents](docs/agents.md)

![Structured spaces](docs/img/spaces.svg)

A dictionary of a box, a multi-discrete value and flags becomes one vector: box values as they are, discrete values one-hot, in the order the parts were given. [Spaces](docs/spaces.md)

![Observation normalization](docs/img/normalization.svg)

Running statistics centre and scale every observation; they are saved with the policy and frozen for serving, so the policy sees in production what it saw in training. [Normalization](docs/normalization.md)

![Checkpoints and resume](docs/img/checkpoints.svg)

A checkpoint holds everything a run needs to go on; a resumed run gives the same numbers as the run that never stopped. [Checkpoints](docs/checkpoints.md)

![Branching DQN](docs/img/branching-dqn.svg)

For a multi-discrete action the Q-network has one block of outputs per dimension, and the value of an action is the sum of its choices. [Branching DQN](docs/branching.md)

![Constrained SAC](docs/img/constrained-sac.svg)

A cost critic and a Lagrange multiplier keep the mean episode cost near a limit while the actor keeps collecting reward. [Constraints](docs/constraints.md)

![Metrics](docs/img/metrics.svg)

Instruments write into one registry, and the handler serves the registry to whatever scrapes `/metrics`. [Metrics](docs/metrics.md)

![Gates](docs/img/gates.svg)

A learning result counts when it holds on ten seeds that were not used to choose the settings, against a threshold written down before the run. [Gates](docs/gates.md)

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

Every learner has the same shape: a `Train` function that takes a context, the
environment and a `Config`, and a result whose `Policy()` is the policy to
deploy, in the form `eval.Run` takes.

```go
res, err := pg.Train(ctx, e, pg.Config{
	Method: pg.PPO, TotalSteps: 100_000, Seed: 1,
	Progress: func(it pg.Iteration) { log.Println(it.Steps, it.MeanReturn) }, // optional
})
if errors.Is(err, pg.ErrConfig) {
	return err // the configuration was rejected; the message names the field
}
s, err := eval.Run(ctx, e, res.Policy(), eval.Config{Episodes: 100, Seed: 1})
```

The same holds for `dqn`, `sac`, `td3`, `ars`, `async`, `offline` and
`recurrent`; a recurrent policy keeps its state across an episode and is run
with `eval.RunStateful`. Streams are written and read with `Write` and `Read`,
files with `Save` and `Load`.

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

The [examples](examples) need no data files to run. Some show a feature in a few lines, for example [cart-pole](examples/cartpole), [reward shaping](examples/reward-shaping) and [bandit off-policy evaluation](examples/bandit-ope). Each algorithm has its own example, and so do [constrained learning](examples/constraints) and [structured actions](examples/structured), each with its expected output in [gopher-reward-data](https://github.com/breskos/gopher-reward-data); `go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples` runs all 23 and compares.

## Relation to gopher-learn

gopher-learn is machine learning for tabular data and streams; gopher-reward builds on it for decisions. Networks, optimizers, drift detection (ADWIN, Page-Hinkley), evaluation and the persistence of networks come from gopher-learn and are imported, not copied.

## Roadmap and ideas

- [ROADMAP.md](ROADMAP.md): the versions, their goals and their gates.
- [IDEAS.md](IDEAS.md): what could be built next, what is not planned, and the longer directions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): ground rules, development, CI and the conventions for branches and commits. Releases follow [RELEASING.md](RELEASING.md).

## License

Apache License 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
