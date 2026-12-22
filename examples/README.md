# Examples for gopher-reward

The examples need no data files: the environments are part of the module.

## Cart-pole (environments and evaluation)

Runs a random policy and a balancing policy on the cart-pole environment with `eval.Run`, prints their returns and saves the steps of the balancing policy as a log of transitions. See [cartpole](cartpole) and [docs/environments.md](../docs/environments.md).

## Reward shaping (reward functions)

Builds a reward from a weighted sum of named terms, a penalty, potential-based shaping and clipping, prints the terms of two steps and the shaped return of the best policy on a chain. See [reward-shaping](reward-shaping) and [docs/rewards.md](../docs/rewards.md).

## Policy gradients (learning a policy)

Trains PPO and A2C on cart-pole with gopher-learn networks and evaluates the greedy policy of each. See [policy-gradient](policy-gradient) and [docs/policy-gradients.md](../docs/policy-gradients.md).

## Bandits and off-policy evaluation (learning and estimation)

Three learners play a contextual bandit, then a policy is judged on a log of another one without running it. See [bandit-ope](bandit-ope), [docs/bandits.md](../docs/bandits.md) and [docs/ope.md](../docs/ope.md).
