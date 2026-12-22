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
- **Huber loss:** the error of the Q-value of the action taken, clipped to `Huber` beyond the threshold (default 1), so a single large error does not dominate. `Huber: -1` gives the squared error.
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
| `Huber` | 1 | threshold of the Huber loss; negative for the squared error |
| `EpsilonStart`, `EpsilonEnd`, `EpsilonSteps` | 1, 0.05, 10,000 | exploration schedule |
| `MaxGradNorm` | 10 | gradient norm clipping per update |

## Results

Cart-pole, 100,000 steps unless stated:

| Setting | Seed | Greedy mean return over 100 episodes |
| --- | --- | --- |
| Double, soft target (τ = 0.01), learning rate 1e-3, 80,000 steps | 1 | 500 on darwin/arm64, 437 on linux/amd64 (CI) |
| same | 2 | 57 |
| same | 3 | 9 |
| same | 4 | 149 |
| Double, hard target every 500 updates, learning rate 1e-3 | 1 | 21 |
| Double, hard target every 250 updates, learning rate 5e-4 | 1 | 113 |
| Double, batch 128, warm-up 2,000, τ = 0.005, learning rate 5e-4 | 1 | 16 |

The quality test checks the first row with the threshold 200, since the result differs between platforms (likely from floating-point differences such as fused multiply-add on arm64; not verified). **DQN is not robust yet:** with this configuration, cart-pole is solved for one seed of four, and only on one of the two platforms measured. The open work is to find out why — candidates are the replay sampling (uniform, without prioritization), the exploration schedule and the target network's speed — and to test more seeds before the claim of v0.4 is final.

## Not yet

- Prioritized replay (the roadmap lists it as optional).
- A configuration that solves cart-pole for several seeds.

See [the roadmap](../ROADMAP.md#v040--value-based-learning-dqn-with-a-replay-buffer) and [the changelog](../CHANGELOG.md).
