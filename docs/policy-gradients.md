# Policy gradients

Policy gradients learn a policy directly: a network maps the observation to the probabilities of the actions, and the actions that turned out better than the critic expected become more likely. Two methods are implemented. For discrete actions the policy is a softmax over the actions; for a `space.Box` action space it is a Gaussian whose mean and log standard deviation are the two halves of the network's output (see [Continuous actions](#continuous-actions)):

| Method | Update | Use it when |
| --- | --- | --- |
| `pg.PPO` | several epochs of minibatch updates on every rollout, with the probability ratio clipped to 1 ± ε and an early stop when the policy moves too far (approximate KL) | the default; stable with the same settings on many tasks |
| `pg.A2C` | one update per rollout, without clipping | a baseline, or very short rollouts |

Both learn a value network (the critic) that estimates the return of a state. Its estimate is subtracted from the return of an action, which leaves the advantage of the action: how much better it was than expected.

## Example

```go
e, _ := envs.NewCartPole(nil)
res, err := pg.Train(ctx, e, pg.Config{Method: pg.PPO, TotalSteps: 100_000, Seed: 1})
if err != nil {
	log.Fatal(err)
}
sum, _ := eval.Run(ctx, e, pg.Greedy(res.Actor), eval.Config{Episodes: 100, Seed: 1001})
fmt.Println(sum.MeanReturn) // 500 for cart-pole
```

`pg.Greedy` plays the most probable action, which is the policy to evaluate: training samples from the policy and explores, evaluation does not.

Run the example with `go run ./examples/policy-gradient`; its output is in the example's README.

## Configuration

Zero values take the defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `Rollout` | 1024 (PPO), 256 (A2C) | steps collected before each update |
| `Hidden` | `{64, 64}` | neurons of each hidden layer of the policy and the critic, tanh |
| `Gamma`, `Lambda` | 0.99, 0.95 | discount and the GAE parameter |
| `LearningRate` | 3e-4 | Adam step size of both networks |
| `Epochs`, `MiniBatch` | 10, 64 (PPO); 1, the rollout (A2C) | passes over a rollout and minibatch size |
| `ClipEpsilon` | 0.2 | clipping range of PPO |
| `TargetKL` | 0.02 | PPO stops its epochs when the approximate KL divergence exceeds it; negative disables |
| `EntropyCoef`, `EntropyCoefEnd` | 0.01 | weight of the entropy bonus; with `EntropyCoefEnd` set it decays linearly to that value at `TotalSteps` |
| `MaxGradNorm` | 0.5 | overall gradient norm clipping per update |
| `Seed` | 0 | seeds the environment, the sampling, the initialization and the minibatch order |

`Config.TotalSteps` is required. Everything else can be left out.

`Config.Intrinsic` (v0.39, experimental) adds a second critic for an
intrinsic reward, which the environment reports through
`env.IntrinsicReporter` (as `rnd.WrapIntrinsic` does): its returns use their
own discount, `Intrinsic.Gamma` (default 0.99), and do not stop at an
episode's end unless `Intrinsic.Episodic` is set, and the advantage is the
task's plus `Intrinsic.Coef` (default 0.5) times the intrinsic one.
`Iteration.Intrinsic` is the mean intrinsic reward of the rollout. A run with
it takes no checkpoints; see [exploration](exploration.md#random-network-distillation-rnd)
for what it gave on the sparse grid.

## Continuous actions

With a `space.Box` action space, `pg.Train` learns a Gaussian policy: the network outputs the mean and the log standard deviation of each action dimension, the action is sampled from that Gaussian, and the value sent to the environment is clipped to the bounds of the Box. The log-probability and the gradient use the sampled action before clipping, so the clipping does not bias the update. The log standard deviation is kept in [−5, 2]; outside that range its gradient is zero.

```go
e, _ := envs.NewPendulum(nil)
scaled, _ := env.ScaleReward(e, 0.1) // see below
res, err := pg.Train(ctx, scaled, pg.Config{Method: pg.PPO, TotalSteps: 1_000_000, Seed: 1, Rollout: 2048})
if err != nil {
	log.Fatal(err)
}
test, _ := envs.NewPendulum(nil)
sum, _ := eval.Run(ctx, test, pg.Mean(res.Actor, test.ActionSpace().(space.Box)), eval.Config{Episodes: 20, Seed: 99})
fmt.Println(sum.MeanReturn) // about −150 to −180
```

`pg.Mean` is the deterministic policy to evaluate: the mean action, clipped to the bounds.

**Reward scale matters.** The pendulum's rewards go down to −16 a step, so the returns are in the thousands and the critic and the advantages are poorly scaled. Measured on the pendulum with seeds 1 and 2:

| Reward | Method | Steps | Mean return over 20 episodes |
| --- | --- | --- | --- |
| unscaled | PPO | 1,000,000 | −1154 and −1254 (random play is about −1200) |
| scaled 0.1 | PPO | 300,000 | −180 and −871 |
| scaled 0.1 | PPO | 1,000,000 | −151 and −177 |
| scaled 0.1 | A2C | 1,000,000 | −1064 and −1169 (A2C was not run unscaled) |

Use `env.ScaleReward` for continuous control with PPO. A2C has no clipping and one update per rollout; on the pendulum it does not learn even with the scale. The quality test checks PPO on seed 1 with the scale and a million steps.

### State-dependent exploration

`Config.GSDE` replaces the Gaussian's independent noise at every step by noise
that is a function of the state and is drawn anew every `SDEEvery` steps; see
[exploration](exploration.md#state-dependent-exploration-gsde). On the scaled
pendulum it meets the −200 gate but is not better than the default.

## Multi-discrete actions

With a `space.MultiDiscrete` action space (several dimensions, each with a few choices), PPO, A2C and TRPO learn one categorical distribution per dimension. The actor's output holds the logits of every dimension, one block per dimension; each block gets its own softmax. The dimensions are chosen independently given the observation, so the log-probability of an action is the sum of the log-probabilities of its choices, and the entropy and the KL divergence of TRPO are the sums over the blocks. The number of outputs is the sum of the sizes, not their product.

```go
e, _ := envs.NewDials() // two dials with three settings
res, err := pg.Train(ctx, e, pg.Config{
	Method: pg.PPO, TotalSteps: 8_000, Rollout: 200, Hidden: []int{32},
	Epochs: 4, MiniBatch: 50, LearningRate: 3e-3, Seed: 1,
})
policy := res.Policy() // the most probable choice in every dimension
```

Checkpoints store the sizes and resume bit for bit (`TestMultiDiscreteResumeMatchesUninterruptedRun`). `ActionMask` works on multi-discrete spaces too (v0.39): the mask has one entry per choice of every dimension, the dimensions one after the other, each dimension needs an allowed choice, and each is restricted on its own; `MaskedMultiGreedy` (or `Result.Policy`) evaluates the actor. The gradient of every method is checked against finite differences (`TestMultiGradientMatchesFiniteDifferences`), and so is the gradient of the KL divergence.

**Gate** (`TestMultiDiscreteGate`, method 2 of [gates.md](gates.md)): PPO on the dials, 8,000 steps, confirmation seeds 101 to 110, the greedy policy scored over 50 episodes. Declared: IQM at least 9 of 10, and 70 % of the seeds at least 9. Result: met, IQM 10 [10, 10], every seed 10. On development seeds 1 to 5 PPO and TRPO reached 10 every time; A2C reached 10 on three seeds and 8.7 and 9.1 on the other two.

## Trust region: TRPO

`pg.TRPO` takes one natural-gradient step per rollout. The step is limited by `Config.MaxKL` (default 0.01), the mean KL divergence between the old and the new policy on the rollout. The direction solves F x = g with ten steps of conjugate gradient, where g is the gradient of the surrogate loss and F the Fisher matrix. A Fisher-vector product is a finite difference of the KL gradient along the vector, with damping 0.1. The step is scaled to the KL limit, then a backtracking line search (factor 0.8, at most ten tries) keeps the first candidate whose surrogate loss is lower and whose exact KL stays within the limit. The critic is fitted for `Epochs` passes on each rollout.

The surrogate gradient comes from the policy head; the gradient of a parameter vector comes from `TrainBatchGradient` with plain SGD at learning rate 1, which gives the exact gradient of the batch. The surrogate, the KL and the conjugate gradient are checked in the tests against finite differences.

| Task | Setup | Seeds | Mean return, 20 evaluation episodes |
| --- | --- | --- | --- |
| Cart-pole | discrete, 100,000 steps, rollout 2048, hidden 64 and 64, greedy policy | 1, 2, 3 | 500, 500, 500 |
| Pendulum | Gaussian, 200,000 steps, rollout 2048, reward scaled by 0.1 while training, mean action on the unscaled environment | 1, 2, 3 | −175.4, −171.0, −159.2 |

The pendulum needs the reward scaling. Without it, the same seeds reach −257, −222 and −161 at 200,000 steps. The scaled setting was not tuned on the gate seeds: it was chosen on the seeds 11 to 13. On seeds 4 to 6 it reaches −169, −173 and −207, so one of the six seeds stays below −200.

### Without the reward scale: normalized returns

The scale is a workaround for the critic: the returns of the unscaled pendulum lie between about −1500 and 0, and the critic learns them slowly. `Config.NormalizeValues` trains the critic on returns scaled to zero mean and unit standard deviation over each rollout, and scales its outputs back. The advantages are normalized either way, so the policy's update does not change in scale. It is off by default, because it changes the critic's training.

On the unscaled pendulum, the tuning seeds 11 to 16 (200,000 steps, rollout 2048, the policy learner as in the gate):

| Critic | Mean return | Seeds |
| --- | --- | --- |
| as before | −260 | −191, −259, −191, −269, −536, −116 |
| normalized returns | −172 | −145, −179, −171, −224, −175, −139 |

The gate with the normalized critic was run once on the fresh seeds 71 to 75, with the reward unscaled: −220, −372 and −202 on seeds 71, 73 and 74, so three of five seeds miss the −200 threshold. The gate in `pg/trpo_gate_test.go` keeps the scaled setting, which passes on seeds 1 to 3. The unscaled gate is not met; see the roadmap.

**Version 2 of the unscaled gate, met (v0.41).** More budget was the missing part. On the development seeds 41 to 48, with the normalized critic and the reward unscaled, every seed reached −200 at 200,000 steps (−151 to −186) and all were between −150 and −162 at 400,000 steps. Version 2 of the gate, declared before its run, trains for 400,000 steps on the fresh seeds 111 to 120: IQM −154 [−156, −152], every seed between −150 and −158 (`TestTRPOUnscaledPendulumGate` in `pg/learner_gate_test.go`). The scaled gate stays as it is.

## How it works

The rollout buffer (package `rollout`) stores each step with the log-probability of the action, the value of the state and the value of the state after it. It computes the advantages with generalized advantage estimation (GAE). An episode that a time limit cuts short is bootstrapped from the value of its last state; only a real termination ends the value. The advantages are normalized per rollout.

The policy is trained with `nn.Network.TrainBatchGradient` from gopher-learn. The losses and their gradients with respect to the network's output are in `pg/head.go`. For a softmax output and A2C the gradient is `−A·(onehot(a) − π)`; for PPO the ratio r = π/π_old multiplies it, and it is zero where the clipped term is the smaller one. The entropy bonus adds `β·π·(log π + H)`. For a Gaussian with z = (a − μ)/σ the gradients are `z/σ` for the mean and `z² − 1` for the log standard deviation, and the entropy adds `β` to the log standard deviation. Every formula is checked against a numerical derivative in the tests.

The critic is trained with the squared error to the return, through `nn.Network.TrainBatchWith`.

## Results

Cart-pole with the default configuration and seed 1 (the quality test):

| Method | Steps | Greedy mean return over 100 episodes |
| --- | --- | --- |
| PPO | 100,000 | 500 |
| A2C | 300,000 | 476.5 |

PPO solves cart-pole with seeds 1, 2 and 3 in 100,000 steps (500 each). A2C is weaker: with seed 2 it reached 151 after 300,000 steps, so its test uses seed 1 and states that.

## Not yet

- A2C does not learn continuous control here; PPO does. A2C with a Gaussian policy would need its own step size or normalization; not attempted.
- TRPO on the unscaled pendulum needs normalized values and 400,000 steps to reach −200 on every seed (version 2 of its gate, met); at 200,000 steps three of five seeds of version 1 missed it.

See [the roadmap](../ROADMAP.md#v030--policy-gradients-actor-critic-and-ppo) and [the changelog](../CHANGELOG.md).
