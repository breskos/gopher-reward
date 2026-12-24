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

The learners of packages `td3`, `sac` and `dqn` create their replay buffers inside `Train`, and offer no way to insert transitions. Instead of changing them, HER works on the episodes before training: the relabelled transitions form a fixed log, and `td3.TrainOffline` learns from it off-policy. The learner does not interact with the environment while it learns, so this is HER on a stored replay buffer, not the online loop of the paper.

## Results

The behaviour is uniform random actions, 2,000 episodes, 100,000 steps. `td3.TrainOffline` runs 20,000 gradient steps. The success rate is the fraction of 200 deterministic episodes that end with the desired goal reached.

| Seed | Random policy | TD3 without HER | TD3 with HER (k = 4) |
| --- | --- | --- | --- |
| 1 | — | 0.00 | 1.00 |
| 2 | — | 0.02 | 1.00 |
| 3 | — | 0.01 | 1.00 |

The gate asks for the goal to be solved with HER (success at least 0.9) and not without it (below 0.5). Both hold on the three gate seeds. The gate seeds were not used for tuning.

## Calibration

The goal tolerance was set on the tuning seeds 11 to 13. With a tolerance of 0.1 the environment is too easy: TD3 without HER already succeeds in 100 % of the episodes on those seeds, because about one in a hundred random episodes reaches the goal, which is enough data. With a tolerance of 0.05, a random policy succeeds in at most 1 % of episodes (0.00 to 0.01 on the tuning seeds), TD3 without HER in 1 % to 12 %, and TD3 with HER in 100 %. The tolerance was tightened for that reason, before the gate ran.

## Not yet

- Only offline learning on relabelled episodes. HER in the online loop of an off-policy learner needs a hook for inserting transitions into the learner's replay buffer, which `td3`, `sac` and `dqn` do not have yet.
- The episodes come from a uniform random policy. Relabelling from a learned policy's episodes is not tested.
- Only the future strategy is implemented; the final and episode strategies are not.
