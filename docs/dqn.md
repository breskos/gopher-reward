# Deep Q-learning (DQN)

DQN learns the value of every action in every state, `Q(s, a)`, with a network, and acts greedily on it. It learns from a replay buffer: transitions are stored and sampled again and again, so old experience is reused, which policy gradients (on-policy) cannot do.

## Example

```go
e, _ := envs.NewCartPole(nil)
res, err := dqn.Train(ctx, e, dqn.Config{
	TotalSteps: 80_000,
	Double:     true,      // Double DQN
	TargetTau:  0.01,      // the target network follows slowly
	LearningRate: 1e-3,
	Seed:       1,
})
if err != nil {
	log.Fatal(err)
}
sum, _ := eval.Run(ctx, e, dqn.Greedy(res.Q), eval.Config{Episodes: 100, Seed: 1001})
fmt.Println(sum.MeanReturn) // 500 for cart-pole with seed 1
```

## What it contains

- **Replay buffer:** a `transition.Log`, so the transitions are the same ones the evaluation and the off-policy estimators read. It is safe for concurrent use and keeps the most recent `BufferSize` transitions.
- **Target network:** a copy of the network that the updates do not change directly. `TargetEvery` copies the online network every this many updates; `TargetTau` moves the target a share towards it after every update (a soft update, as in DDPG and SAC).
- **Double DQN:** with `Double`, the next action is chosen by the online network and evaluated by the target network. This removes the upward bias of the plain maximum over noisy estimates. `dqn.Targets` computes the target with both rules.
- **Loss:** the error of the Q-value of the action taken. By default the squared error; with `Huber` set to a positive threshold, the gradient is clipped beyond it. On cart-pole the squared error learned better than every threshold tried (see Results).
- **Update:** the gradient of the loss on the Q-value of the taken action, given to gopher-learn as `nn.Network.TrainBatchGradient`; the other actions get no gradient.
- **Exploration:** ε-greedy with ε decaying linearly from `EpsilonStart` to `EpsilonEnd` over `EpsilonSteps`.

A truncated episode (a time limit) is bootstrapped from its last observation: `Done` in the transition marks only termination.

## Configuration

Zero values take the defaults:

| Field | Default | Meaning |
| --- | --- | --- |
| `Hidden` | `{64, 64}` | neurons of each hidden layer, ReLU |
| `Gamma` | 0.99 | discount factor |
| `LearningRate` | 1e-3 | Adam step size |
| `BufferSize`, `BatchSize` | 50,000, 64 | replay buffer and minibatch |
| `Warmup` | 1000 | steps before the first update |
| `TargetEvery` | 500 | hard copy of the target network every this many updates |
| `TargetTau` | 0 | soft update per step instead of the hard copy |
| `Double` | false | Double DQN |
| `Huber` | 0 | threshold of the Huber loss; 0 (default) and negative values give the squared error |
| `EpsilonStart`, `EpsilonEnd`, `EpsilonSteps` | 1, 0.05, 10,000 | exploration schedule |
| `MaxGradNorm` | 10 | gradient norm clipping per update |

## Results

Cart-pole, 80,000 steps, greedy mean return over 100 episodes. Settings were chosen on seeds 1 to 4 and checked on fresh seeds (5 to 12, 13 to 20), so the chosen setting is not judged on the seeds it was tuned on.

| Setting | Seeds 1–4 (tuning) | Seeds 5–12 | Seeds 13–20 |
| --- | --- | --- | --- |
| Double, soft target τ 0.01, Huber threshold 1 (old default) | 366 | 119 (1 of 8 solved) | 119 (1 of 8) |
| Double, soft target τ 0.01, squared error (new default) | 500 | 374 (5 of 8) | 298 (3 of 8) |
| Squared error, warm-up 5,000 steps | 492 | not run | 230 (1 of 8) |
| Squared error, learning rate 5e-4 | 397 | not run | not run |
| Squared error, gradient clip 1 | 373 | not run | not run |
| Squared error, τ 0.005 | 357 | not run | not run |
| Hard target copy every 500 updates, Huber 1 | 116 | not run | not run |
| Plain DQN (no double estimate), Huber 1 | 63 | not run | not run |
| Replay buffer 10,000 | 100 | not run | not run |
| Batch 128, warm-up 2,000, Huber 1 | 168 | not run | not run |
| Exploration over 20,000 steps, Huber 1 | 36 | not run | not run |
| Hidden layers 128 × 128, Huber 1 | 116 | not run | not run |

Seeds 5 to 20 together: the new default solves 8 of 16 runs (mean 336), the old default 2 of 16 (mean 119). The warm-up variant had the best tuning result (492) and did not hold up on fresh seeds (230), so the tuning result alone is not a reliable guide.

The quality test checks seed 1 with the default setting and the threshold 200 (it measured 500 on darwin/arm64 and 437 on linux/amd64 for the earlier setting; the platform difference is likely floating-point, not verified).

**DQN is not robust yet:** the new default solves about half of the seeds tested, not all. The next steps are to test more seeds per setting, and to examine the replay sampling and the target network more closely.

## Not yet

- Prioritized replay (the roadmap lists it as optional).
- A setting that solves cart-pole for almost every seed (about half so far).

See [the roadmap](../ROADMAP.md#v040--value-based-learning-dqn-with-a-replay-buffer) and [the changelog](../CHANGELOG.md).
