# Examples for gopher-reward

The examples need no data files: the environments are part of the module. The example sets of gopher-reward-data hold the output of each example with its flags; `go run ./internal/cmd/examplesets -check -out ../gopher-reward-data/examples` runs them all again and compares.

## Cart-pole (environments and evaluation)

Runs a random policy and a balancing policy on the cart-pole environment with `eval.Run`, prints their returns and saves the steps of the balancing policy as a log of transitions. See [cartpole](cartpole) and [docs/environments.md](../docs/environments.md).

## Reward shaping (reward functions)

Builds a reward from a weighted sum of named terms, a penalty, potential-based shaping and clipping, prints the terms of two steps and the shaped return of the best policy on a chain. See [reward-shaping](reward-shaping) and [docs/rewards.md](../docs/rewards.md).

## Policy gradients (learning a policy)

Trains PPO and A2C on cart-pole with gopher-learn networks and evaluates the greedy policy of each. See [policy-gradient](policy-gradient) and [docs/policy-gradients.md](../docs/policy-gradients.md).

## Bandits and off-policy evaluation (learning and estimation)

Three learners play a contextual bandit, then a policy is judged on a log of another one without running it. See [bandit-ope](bandit-ope), [docs/bandits.md](../docs/bandits.md) and [docs/ope.md](../docs/ope.md).

## DQN (value-based learning)

Trains Double DQN on cart-pole and evaluates the greedy policy. See [dqn](dqn) and [docs/dqn.md](../docs/dqn.md).

Output (seed 1):

```text
training episodes 412, last return 500.0
greedy policy, 100 episodes: mean return 500.0 (the maximum is 500)
```

## Soft actor-critic (continuous actions)

Trains SAC on the pendulum and evaluates the deterministic policy. See [sac](sac) and [docs/sac.md](../docs/sac.md).

Output (seed 1):

```text
updates 14001, learned temperature 0.025
deterministic policy, 20 episodes: mean return -177.4 (random play is about -1200)
```

## Recurrent policies (memory)

A cue is shown once and must be answered 30 steps later. A GRU and an LSTM, each trained with recurrent PPO without stacked observations, reach an accuracy of 1.000; a random answer scores 0.5. See [recurrent](recurrent) and [docs/temporal.md](../docs/temporal.md).

Output (seed 1, 400,000 steps per cell, about 50 seconds):

```text
delayed cue, delay 30: a random answer scores 0.5, the best answer 1.0
gru  after 400272 steps: greedy accuracy 1.000 over 500 episodes
lstm after 400272 steps: greedy accuracy 1.000 over 500 episodes
```

## Agents in production (drift and guarded retraining)

Runs an agent in a simulated service: two offers, rewards that arrive 20 events late, and a change of the better offer at event 1000. It retrains every 250 events and swaps in a candidate only when the guardrail allows. See [agent](agent) and [docs/agents.md](../docs/agents.md).

Output (seed 1):

```text
event  250: drift false swapped false version 0 (live 0.803, candidate >= 0.722)
event  500: drift false swapped false version 0 (live 0.833, candidate >= 0.778)
event  750: drift false swapped false version 0 (live 0.847, candidate >= 0.803)
event 1000: drift false swapped false version 0 (live 0.804, candidate >= 0.766)
event 1250: waiting for enough events since the latest change
event 1500: drift true  swapped true  version 1 (live 0.252, candidate >= 0.666)
event 1750: waiting for enough events since the latest change
event 2000: drift true  swapped false version 1 (live 0.846, candidate >= 0.780)
final version 1, drift flag true
```

The change is detected only after event 1000, once enough rewards have arrived for the detector to see it. The retraining before that (events 1250 and 1750) waits: only the events since the latest change are used, and there are not enough yet.

## TD3 (continuous actions, deterministic policy)

Trains TD3 on the pendulum for 15,000 steps and evaluates the deterministic policy over 20 episodes. See [td3](td3) and [docs/td3.md](../docs/td3.md).

Output (seed 1):

```text
TD3 after 15000 steps: deterministic policy, 20 episodes: mean return -180.9 (random play is about -1200)
```

## Offline learning (a log without environment steps)

Builds a log of 200 episodes of random cart-pole play and learns from it with behaviour cloning, CQL and IQL. Behaviour cloning copies the random policy and stays at its level; the conservative and implicit Q-learners reach far higher returns from the same log. See [offline](offline) and [docs/offline.md](../docs/offline.md).

Output (seed 1):

```text
log: 4550 steps from 200 episodes of random play (the random level is about 22)
behaviour cloning, 50 episodes: mean return 21.2
cql after 20000 gradient steps, 50 episodes: mean return 160.3
iql after 20000 gradient steps, 50 episodes: mean return 498.8
```

## Action masks (rules the policy must keep)

Trains PPO on a three-armed bandit whose best arm is forbidden by a mask. The masked policy never pulls it and takes the best allowed arm; the unmasked one pulls it in every episode. See [masks](masks) and [docs/masks.md](../docs/masks.md).

Output (seed 1):

```text
PPO with the mask, 20000 steps, 1000 pulls: mean reward 0.51, forbidden arm pulled 0 times
PPO without a mask, 20000 steps, 1000 pulls: mean reward 0.90, forbidden arm pulled 1000 times
```

## ONNX export (serving outside Go)

Trains a PPO actor on cart-pole, saves it as ONNX, loads it again and compares the outputs on 1,000 random observations. See [export](export) and [docs/tooling.md](../docs/tooling.md#onnx-export).

Output (seed 1):

```text
PPO actor after 20000 steps: 4 inputs, 2 outputs, saved as ONNX and loaded again
loaded outputs agree with the trained network on 1000 random observations, within 1e-6: true
```

## Constrained learning (a limit on a cost)

Trains PPO on cart-pole with a cost per step, the distance of the cart from the centre, without a limit and with a limit of 10 per episode. Both policies balance the pole; the constrained one stays near the middle. See [constraints](constraints) and [docs/constraints.md](../docs/constraints.md).

Output (seed 1):

```text
without a limit:   greedy policy, 50 episodes: return 500.0, cost 84.9 per episode, multiplier 0.000
with the limit 10: greedy policy, 50 episodes: return 500.0, cost 6.5 per episode, multiplier 0.000
```

The multiplier is zero at the end because the cost of the last rollouts was below the limit; during training it rose as high as 10.7 while the cost exceeded the limit.

## Structured actions (several decisions at once)

Trains branching DQN and PPO on the dials environment, whose action sets two dials at once. See [structured](structured), [docs/branching.md](../docs/branching.md) and [docs/policy-gradients.md](../docs/policy-gradients.md#multi-discrete-actions).

Output (seed 1):

```text
branching DQN, 20,000 steps: greedy return 10.00 of 10
PPO, 8,000 steps:            greedy return 10.00 of 10
```

## Use cases with known truths

Five use cases with simulators whose values are known exactly or on a fine grid. Each has a data set in gopher-reward-data and a measurement over several seeds in [docs/usecases.md](../docs/usecases.md).

- [pricing](pricing): three bandit learners online, and candidate prices judged on a log. [Details](pricing/README.md).
- [churn](churn): retention policies judged on randomized and targeted logs. Shows where off-policy estimates fail. [Details](churn/README.md).
- [inventory](inventory): DQN against the exact optimum; a base-stock rule is as good. [Details](inventory/README.md).
- [maintenance](maintenance): DQN against the exact optimum; a threshold rule is as good. [Details](maintenance/README.md).
- [hvac](hvac): SAC against the exact optimum from dynamic programming, and the thermostat. [Details](hvac/README.md).

## CrossQ with batch normalization (sample efficiency)

Trains SAC and CrossQ with batch-normalized critics on the pendulum and prints the steps each needs to reach −200. See [crossq](crossq) and [docs/sac.md](../docs/sac.md#crossq-with-batch-normalization).

## Neural bandits (NeuralUCB and the neural-linear model)

Plays a bandit with a non-linear reward over candidate features with both neural models and prints the share of the oracle's reward. See [neural-bandit](neural-bandit) and [docs/bandits.md](../docs/bandits.md#actions-described-by-features).
