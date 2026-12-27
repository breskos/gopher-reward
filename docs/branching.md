# Branching DQN for multi-discrete actions

When an action has several dimensions, each with a few choices, the Q-values of every joint action would need one output per combination: two dials with three settings each are nine outputs, twenty dials with ten settings each are 10^20. Branching DQN keeps one block of outputs per dimension instead. The value of an action is the sum of the values of its choices, so the network has the sum of the sizes as outputs, not the product.

Package: `github.com/breskos/gopher-reward/dqn`.

## Use

```go
e, err := envs.NewDials() // any env with a space.MultiDiscrete action
res, err := dqn.TrainBranching(ctx, e, dqn.Config{
	TotalSteps: 20_000, Hidden: []int{64}, BufferSize: 20_000, BatchSize: 64,
	Warmup: 500, TargetEvery: 200, LearningRate: 1e-3, Seed: 1, EpsilonSteps: 10_000,
})
policy := dqn.BranchGreedy(res.Q, res.Sizes)
action := policy(obs) // one choice per dimension
```

## How it works

- The network has one output per choice of every dimension; block `k` holds the `Sizes[k]` values of dimension `k`.
- Acting: with probability ε every dimension is drawn at random; otherwise each block is maximized on its own (`BranchGreedy`).
- Learning: the target of a transition is its reward plus the discounted sum, over the blocks, of the best value of each block in the next state, from the target network. The prediction is the sum of the chosen values. Every chosen value gets the same error signal.
- The replay buffer stores the chosen indices as the action of each transition.

## Action masks

`Config.ActionMask` (v0.39) gives one entry per choice of every dimension, the dimensions one after the other, as the network's blocks; every dimension needs an allowed choice. The greedy choice and the exploration draw keep to the allowed choices of each dimension, and the target takes the best allowed value of each block of the next state. `dqn.MaskedBranchGreedy`, or `BranchResult.Policy`, evaluates the network with the mask. On the dials with one wrong setting of each dial forbidden, a run of 3,000 steps takes no forbidden choice and its greedy return is at least 9 of 10; without the mask in the exploration it takes 465.

## What it does not do

`TrainBranching` refuses these options with an error: Dueling, Noisy, Quantiles, Double, Prioritized replay, NSteps above one, Relabel and KeepBest. The other fields of `dqn.Config` have the meaning they have in `dqn.Train`. The network is one shared network for all blocks; a trunk with separate heads per dimension is not built.

## Checkpoints

`Config.CheckpointEvery` with `Config.OnBranchCheckpoint` takes a checkpoint every that many steps; `dqn.ResumeBranching` continues the run from one, and `BranchCheckpoint.Write` and `dqn.ReadBranchCheckpoint` store it as versioned JSON. A checkpoint holds the network and its target, the optimizer, the replay log, the counters and returns, the four random sources and, for an environment with a snapshot, the episode in progress. A run resumed from any checkpoint ends where the uninterrupted run ends, bit for bit (`TestBranchingResumeMatchesUninterruptedRun`); without an environment snapshot a resume starts a new episode.

```go
cfg.CheckpointEvery = 5_000
cfg.OnBranchCheckpoint = func(c *dqn.BranchCheckpoint) error { return c.Write(file) }
// later
c, err := dqn.ReadBranchCheckpoint(file)
res, err := dqn.ResumeBranching(ctx, e, cfg, c)
```

`OnCheckpoint` belongs to `dqn.Train` and `OnBranchCheckpoint` to `TrainBranching`; each function refuses a config that sets only the other one. The checkpoint is resumed only on an environment with the same action sizes and observation size, and with the same buffer size.

## Gate

On the dials environment (`envs.NewDials`: two dials with three settings, a one-hot target, ten steps per episode, best return 10) with 20,000 steps, seeds 1 to 3: the mean return of the last fifth of the episodes is at least 8.5 on every seed. Measured: 9.65, 9.71 and 9.62. A random policy scores about 3.3 per episode.

The same run on `envs.NewDialsDict` (the observation described as a dictionary of two parts) gives the same returns as the flat form, episode for episode (`TestBranchingDictObservationMatchesFlat`).

## Policy gradients on the same actions

PPO, A2C and TRPO train on multi-discrete actions too, with one softmax per dimension; see [policy-gradients.md](policy-gradients.md#multi-discrete-actions).

## Not included

- Dueling, Noisy, Quantiles, Double, Prioritized replay and NSteps for `TrainBranching`.
