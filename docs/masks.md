# Action masks

An action mask says which discrete actions are allowed in a state: a price above
its limit, a locked slot. The algorithms restrict their policies and values to the
allowed actions, so a forbidden action is never played, neither while exploring
nor when the trained policy is used.

```go
// allowed returns one flag per action: true where the action is allowed.
allowed := func(obs []float64) []bool { return []bool{obs[0] < limit, true, true} }

res, err := pg.Train(ctx, e, pg.Config{Method: pg.PPO, TotalSteps: 100_000, ActionMask: allowed})
policy := pg.MaskedGreedy(res.Actor, allowed)

dres, err := dqn.Train(ctx, e, dqn.Config{TotalSteps: 100_000, ActionMask: allowed})
policy = dqn.MaskedGreedy(dres.Q, allowed)

sres, err := sac.TrainDiscrete(ctx, e, sac.DiscreteConfig{TotalSteps: 100_000, ActionMask: allowed})
policy = sac.GreedyDiscrete(sres.Actor, allowed)
```

Evaluate a masked policy with the masked greedy function and the same mask; the plain
`Greedy` functions do not know the mask. A mask must have one entry per action and
allow at least one action; otherwise the run returns an error.

A runnable version, PPO with a mask on a bandit whose best arm is forbidden, is in [examples/masks](../examples/masks): the masked policy pulls the forbidden arm zero times, the unmasked one every time.

## How the mask enters each algorithm

- **PPO and A2C** (`pg`): the policy is the softmax restricted to the allowed actions,
  renormalized. The sampling, the log-probabilities of the ratio, the entropy bonus and
  the gradient all use the restricted distribution. For the restricted softmax the
  gradient with respect to the logits is `1{b=a} − q_b` on the allowed actions and zero
  on the others, so a forbidden logit gets no gradient.
- **DQN** (`dqn`, all variants): the greedy choice, the noisy choice and the exploration
  draw consider the allowed actions only; the value of a forbidden action is minus
  infinity in the argmax and in the maximum over the next state's actions. The same
  holds for double DQN and for the distributional variant, where the mean over the
  quantiles of each action is restricted.
- **Discrete SAC** (`sac.TrainDiscrete`): the policy, the soft value of the next state,
  the actor loss and the entropy used for the temperature are all over the allowed
  actions. The actor's gradient is `q_k(f_k − J)` with `f = α log q − Q` and
  `J = Σ q f`, restricted to the allowed actions.
- **Multi-discrete PPO, A2C and TRPO** (`pg`, v0.39): the mask has one entry per
  choice of every dimension, laid out as the action's logits; every dimension is
  restricted on its own, in the sampling, the log-probability, the entropy, the
  gradient and the KL divergence of TRPO. `pg.MaskedMultiGreedy` evaluates the actor.
- **Branching DQN** (`dqn.TrainBranching`, v0.39): the same layout; the greedy choice,
  the exploration and the best value of each block of the next state keep to it.
  `dqn.MaskedBranchGreedy` evaluates the network.

The shared code is in `internal/mask`: `Check`, `CheckBlocks`, `Renormalize`, `Apply`,
`Greedy` and `Random`.

## Checks

Every gradient in the masked paths is checked against finite differences, and every
algorithm is tested on a three-armed bandit (rewards from the arm probabilities 0.9,
0.5 and 0.1, seed 1) where the forbidden arm is the best one.

| Test | Result |
|---|---|
| Masked PPO never pulls the forbidden arm; masked greedy picks arm 1 | 0 pulls in 6,000 steps |
| Masked DQN, standard, dueling, quantiles, noisy, double with 3-step returns | 0 pulls in 4,000 steps each; the unmasked runs do pull the arm |
| Masked discrete SAC never pulls the forbidden arm | 0 pulls in 3,000 steps |
| Penalty of −1 on the forbidden arm, no mask: PPO, DQN, discrete SAC | greedy picks arm 1 in each case: the penalties alone teach the avoidance |
| Policy gradient of the masked SAC actor loss against finite differences | agrees to 1e-5, forbidden logits zero |
| PPO loss gradient, masked and unmasked, against finite differences | agrees to 1e-5, forbidden logits zero |
| Multi-discrete gradient of A2C, PPO and TRPO with a mask, against finite differences | agrees to 1e-6, forbidden logits zero; a forbidden logit does not change the KL divergence |
| PPO, A2C and TRPO on the dials with one wrong setting of each dial forbidden | 0 forbidden choices in 8,000 steps each, greedy return at least 9 of 10; without the mask in the sampling about 3,800 forbidden choices |

## Limits

- A mask that forbids every action is an error, and so is a mask of the wrong length.
  The mask is a function of the observation only, so the same state gets the same mask
  in every step and every update.
- Discrete SAC was checked on the bandit and on cart-pole. On cart-pole the learned
  temperature grows steadily, because the reward of one per step makes the values
  large (about 100) next to the entropy term. The policy still learns (greedy 399 after
  30,000 steps), but for long runs fix `Alpha` or scale the rewards.
- Masks are for discrete actions. For continuous actions the box already bounds the
  action.
