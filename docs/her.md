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

**Online, with a hook (td3 and sac).** The learners take a `Relabel` function in their config. At the end of every episode the learner calls it with the episode's transitions, and the transitions it returns are added to the replay buffer. `her.Hook` builds that function, with k future-goal copies per step, so the learner trains on the original and the relabelled transitions as it goes:

```go
e, _ := envs.NewPointGoal()
relabel, _ := her.Hook(e, 4, seed)
res, _ := td3.Train(ctx, e, td3.Config{TotalSteps: 20000, Seed: seed, Relabel: relabel})
rate, _ := her.Success(ctx, e, td3.Deterministic(res), 200, seed)
```

The hook draws its goals from its own seeded stream, so a run is reproducible. The slice the learner passes in is reused for the next episode, and the hook does not keep it.

**Offline, on stored episodes.** `her.Collect` records episodes, `her.Relabel` relabels them, and `td3.TrainOffline` learns from the log. This was the first version and it stays available, for logs that were collected elsewhere.

`dqn` has no hook yet. Its replay stores n-step windows, so a copy of a step would have to be a copy of its window, and the point environment has continuous actions, which dqn does not take. A discrete goal environment would show whether this is needed.

## Results

### Online, TD3 with the hook

Trained on the tuning seeds 11 to 13 first, then once on the gate seeds 41 to 43, which no earlier run used. 20,000 environment steps, 4 copies per step, 200 deterministic evaluation episodes.

| Seed | Without HER | With HER (k = 4) |
| --- | --- | --- |
| 41 | 0.00 | 0.95 |
| 42 | 0.01 | 1.00 |
| 43 | 0.00 | 1.00 |

The gate asks for success at least 0.9 with the hook and below 0.5 without it. Both hold on all three seeds. The test is `TestHERSolvesThePointGoalOnlineWithTheHook`.

The online hook is not gated on the sac learner. Its relabelling is tested (`sac/relabel_test.go`), but there is no measurement of sac with HER yet.

### Offline, on stored episodes

The behaviour is uniform random actions, 2,000 episodes, 100,000 steps. `td3.TrainOffline` runs 20,000 gradient steps. The success rate is the fraction of 200 deterministic episodes that end with the desired goal reached.

| Seed | Random policy | TD3 without HER | TD3 with HER (k = 4) |
| --- | --- | --- | --- |
| 1 | — | 0.00 | 1.00 |
| 2 | — | 0.02 | 1.00 |
| 3 | — | 0.01 | 1.00 |

The offline gate (success at least 0.9 with HER, below 0.5 without) holds on the seeds 1 to 3, which were not used for tuning.

### Cost

The hook adds about 28 allocations per environment step on one processor with k = 4, about seven per copy. The learner's own cost is about 255 per step in TD3 (see [performance](performance.md)), so the hook is a small part of a run. The budget test is `TestHookAllocationBudget`.

## Calibration

The goal tolerance was set on the tuning seeds 11 to 13. With a tolerance of 0.1 the environment is too easy: TD3 without HER already succeeds in 100 % of the episodes on those seeds, because about one in a hundred random episodes reaches the goal, which is enough data. With a tolerance of 0.05, a random policy succeeds in at most 1 % of episodes (0.00 to 0.01 on the tuning seeds), TD3 without HER in 1 % to 12 %, and TD3 with HER in 100 %. The tolerance was tightened for that reason, before the gate ran.

## Not yet

- The sac learner with the hook is not measured, and dqn has no hook (see above).
- The episodes of the offline path come from a uniform random policy. Relabelling from a learned policy's episodes is not tested.
- Only the future strategy is implemented; the final and episode strategies are not.
