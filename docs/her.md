# Goal-conditioned learning (HER)

With a sparse reward, a goal the episode never reaches gives no signal: every step scores the same. Hindsight experience replay (Andrychowicz et al., 2017) asks what the episode did reach. Each stored step is copied with a goal that was reached later in the same episode, and it is rewarded for that goal. The copies teach an off-policy learner how to reach goals, whichever goal an episode asked for.

Package `envs` provides the environment type. `envs.GoalEnv` is an environment whose observation holds a state and a desired goal, with four methods: the achieved goal of an observation, the desired goal, a copy of the observation with another goal, and the reward for an achieved goal against a desired one. `envs.PointGoal` is the test environment: a point in the square [−1, 1]² that moves by at most 0.1 per step, and must reach a goal drawn uniformly in the square within 50 steps. The reward is 0 within 0.05 of the goal and −1 elsewhere.

```go
e, _ := envs.NewPointGoal()
episodes, _ := her.Collect(ctx, e, nil, 2000, seed) // nil: uniform random actions
data, _ := her.Relabel(episodes, e, 4, seed)         // 4 future goals per step
res, _ := td3.TrainOffline(ctx, data, box, td3.Config{TotalSteps: 20000, Seed: seed})
rate, _ := her.Success(ctx, e, td3.Deterministic(res), 200, seed)
```

`Relabel` returns the original transitions and, for each step but the last of an episode, k copies with the future strategy: the goal is the achieved goal of a later step, chosen uniformly, and the copy's reward is recomputed for that goal. With k = 0 it returns the originals only, which is the comparison without HER.

## How the learner is trained

There are two ways to use HER.

**Online, with a hook (td3, sac and dqn).** The learners take a `Relabel` function in their config. At the end of every episode the learner calls it with the episode's transitions, and the transitions it returns are added to the replay buffer. `her.Hook` builds that function, with k future-goal copies per step, so the learner trains on the original and the relabelled transitions as it goes:

```go
e, _ := envs.NewPointGoal()
relabel, _ := her.Hook(e, 4, seed)
res, _ := td3.Train(ctx, e, td3.Config{TotalSteps: 20000, Seed: seed, Relabel: relabel})
rate, _ := her.Success(ctx, e, td3.Deterministic(res), 200, seed)
```

The hook draws its goals from its own seeded stream, so a run is reproducible. The slice the learner passes in is reused for the next episode, and the hook does not keep it.

**Offline, on stored episodes.** `her.Collect` records episodes, `her.Relabel` relabels them, and `td3.TrainOffline` learns from the log. This was the first version and it stays available, for logs that were collected elsewhere.

`dqn` takes the same `Relabel` field, with one restriction: `NSteps` must be 1. Its replay stores n-step windows, and a relabelled copy of a step is not the next step of a sequence, so it has no n-step return. The discrete learner therefore trains on one-step returns of the relabelled transitions. The discrete goal environment is `envs.NewGridGoal`, see the results below.

## Results

### Online, TD3 with the hook

Trained on the tuning seeds 11 to 13 first, then once on the gate seeds 41 to 43, which no earlier run used. 20,000 environment steps, 4 copies per step, 200 deterministic evaluation episodes.

| Seed | Without HER | With HER (k = 4) |
| --- | --- | --- |
| 41 | 0.00 | 0.95 |
| 42 | 0.01 | 1.00 |
| 43 | 0.00 | 1.00 |

The gate asks for success at least 0.9 with the hook and below 0.5 without it. Both hold on all three seeds. The test is `TestHERSolvesThePointGoalOnlineWithTheHook`.

### Online, SAC with the hook

The same configuration as the TD3 gate (20,000 steps, 4 copies per step, the seeds 41 to 43, the thresholds of the TD3 gate), with `sac.Train` instead. The configuration was not tuned for SAC.

| Seed | Without HER | With HER (k = 4) |
| --- | --- | --- |
| 41 | 0.07 | 1.00 |
| 42 | 0.01 | 1.00 |
| 43 | 0.01 | 1.00 |

The gate holds on all three seeds. The test is `TestHERSolvesThePointGoalOnlineWithSAC` (`her/her_online_sac_gate_test.go`).

### Online, DQN with the hook on a discrete goal

`envs.NewGridGoal(10)`: an agent on a 10 × 10 grid with the five moves stay, up, down, right and left, a random start and a different random goal, a sparse reward (0 on the goal, −1 elsewhere) and 30 steps per episode. The observation is (x, y, gx, gy), scaled to [−1, 1].

The configuration was fixed on the tuning seeds 11 to 13: DQN with 5,000 steps, one-step returns, a warm-up of 1,000 steps, batch 64, two hidden layers of 64, learning rate 1e-3. Those seeds gave 0.50 to 0.83 with the hook and 0.05 to 0.17 without it. At 10,000 steps the gap closes (0.77 to 0.85 without, 0.98 to 1.00 with), and on a 5 × 5 grid both reach 1.00 at 50,000 steps, so the grid and the budget were chosen to show the difference.

| Seed | Without HER | With HER (k = 4) |
| --- | --- | --- |
| 51 | 0.16 | 0.73 |
| 52 | 0.04 | 0.81 |
| 53 | 0.16 | 0.71 |

The gate: with the hook at least 0.5 and without it below 0.3, per seed. It holds on the seeds 51 to 53, which no earlier run used. The test is `TestHERSolvesTheGridGoalWithDQNAndTheHook`.

### Offline, on stored episodes

The behaviour is uniform random actions, 2,000 episodes, 100,000 steps. `td3.TrainOffline` runs 20,000 gradient steps. The success rate is the fraction of 200 deterministic episodes that end with the desired goal reached.

| Seed | Random policy | TD3 without HER | TD3 with HER (k = 4) |
| --- | --- | --- | --- |
| 1 | — | 0.00 | 1.00 |
| 2 | — | 0.02 | 1.00 |
| 3 | — | 0.01 | 1.00 |

The offline gate (success at least 0.9 with HER, below 0.5 without) holds on the seeds 1 to 3, which were not used for tuning.

### Under method 2

Version 2 of the four gates ran on the confirmation seeds 101 to 110 with the settings above (success over 200 episodes, IQM and a share of 70 %); all four are met:

| Gate | With HER, IQM | Without, IQM |
| --- | --- | --- |
| offline TD3, point goal | 1.00, every seed | 0.003 |
| online TD3 with the hook, point goal | 1.00 [0.998, 1], every seed | 0.001 |
| online SAC with the hook, point goal | 1.00, every seed | 0.016 (seed 109: 0.27) |
| DQN with the hook, 10 × 10 grid goal | 0.652 [0.59, 0.695], 90 % (102: 0.43) | 0.053 |

### Cost

The hook adds about 28 allocations per environment step on one processor with k = 4, about seven per copy. The learner's own cost is about 255 per step in TD3 (see [performance](performance.md)), so the hook is a small part of a run. The budget test is `TestHookAllocationBudget`.

## Calibration

The goal tolerance was set on the tuning seeds 11 to 13. With a tolerance of 0.1 the environment is too easy: TD3 without HER already succeeds in 100 % of the episodes on those seeds, because about one in a hundred random episodes reaches the goal, which is enough data. With a tolerance of 0.05, a random policy succeeds in at most 1 % of episodes (0.00 to 0.01 on the tuning seeds), TD3 without HER in 1 % to 12 %, and TD3 with HER in 100 %. The tolerance was tightened for that reason, before the gate ran.

## Not yet

- The hook on dqn needs `NSteps` 1. Relabelled n-step returns would need the window of the relabelled episode, which the hook does not provide.
- The discrete gate is one 10 × 10 grid at 5,000 steps, a budget chosen so that the difference shows. Other sizes and budgets are not measured.
- The episodes of the offline path come from a uniform random policy. Relabelling from a learned policy's episodes is not tested.
- Only the future strategy is implemented; the final and episode strategies are not.
