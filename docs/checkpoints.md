# Checkpoints and resume

A long training run can be interrupted: a deploy, a timeout, a machine restart. A checkpoint keeps what the run needs to go on, and `pg.Resume` continues from it. A resumed run makes the same updates as a run that was never interrupted, if the environment can save its state.

Packages: `pg` (PPO, A2C, TRPO), `dqn` (every Q-learning variant), `sac` (two critics, the ensemble form with quantile critics and CrossQ, and the learned or fixed temperature), `td3` (twin critics, DDPG, relabelling). Each has the same three functions: `Config.CheckpointEvery` with `Config.OnCheckpoint`, `Train`/`Resume`, and `ReadCheckpoint`. The examples below use `pg`; the others differ only in the package name.

## Use

```go
var last []byte
cfg := pg.Config{
	Method:          pg.PPO,
	TotalSteps:      1_000_000,
	Seed:            1,
	CheckpointEvery: 50, // updates between checkpoints
	OnCheckpoint: func(cp *pg.Checkpoint) error {
		var buf bytes.Buffer
		if err := cp.Write(&buf); err != nil {
			return err
		}
		last = buf.Bytes()
		return os.WriteFile("run.checkpoint", last, 0o600)
	},
}
res, err := pg.Train(ctx, e, cfg, nil)
```

After an interruption, read the checkpoint and resume with the same configuration and an environment of the same kind:

```go
f, err := os.Open("run.checkpoint")
if err != nil {
	return err
}
defer f.Close()
cp, err := pg.ReadCheckpoint(f)
if err != nil {
	return err
}
res, err := pg.Resume(ctx, e, cfg, cp, nil)
```

`Resume` and `Train` take the same progress callback. The update index continues where the checkpoint left off.

## What a checkpoint holds

- the actor and the critic, in the gopher-learn network format;
- the optimizer state of both (Adam's moments and step count);
- the three random sources, so the sampling, the initialization and the minibatch order continue;
- the update and step counters, the returns so far, and the value scale of the critic;
- the state of the environment and the observation it is in, when the environment has a snapshot.

A checkpoint is taken at the end of an update, so the rollout in progress is not part of it. Resume happens at update boundaries.

## Environments with a snapshot

An environment that implements `env.Snapshotter` saves the episode in progress. The cart-pole and the time limit (`env.TimeLimit`, when its inner environment has a snapshot) do. An environment without a snapshot, such as a wrapper from `env.ScaleObservation` or `env.NormalizeObs`, does not: the resumed run starts a new episode. The networks, the optimizers and the counters are still restored, so the run continues, but its returns differ from an uninterrupted run until the first new episode ends.

`ReadCheckpoint` checks the file: the version, the method, the action space and the sizes of the observation. The networks and the optimizer states are checked when `Resume` loads them. A checkpoint that holds an environment state, given to an environment that cannot restore one, is an error; so is a checkpoint of another method or another action space.

## What dqn, sac and td3 hold

- `dqn`: the learner (the Q-network and its target; with noisy networks the trunk, the head and the noise parameters with their optimizer), the optimizer state, the replay buffer (the transition log, or the ring and the priority tree when `Prioritized` is set), the n-step window, the episode's steps when `Relabel` is set, the best network and its score when `KeepBest` is set, and the four random sources.
- `sac`: the actor, the critics and their targets (none with CrossQ), the optimizer states, the temperature with its optimizer state (when it is learned), the replay log, the warm-up state, and the random sources.
- `td3`: the policy and its target, the critics and their targets, the optimizer states, the count of critic updates that sets when the policy is updated, the replay log, and the random sources.

The replay log is saved with its positions and its contents, so a resumed run samples the same transitions. The `Resume` check of the configuration refuses a checkpoint from a different network shape, a different buffer size, a different replay kind or a different learner kind.

## Normalization

`pg.Checkpoint` does not contain the statistics of `env.NormalizeObs`. Save them with `ObsStats.Save` next to the checkpoint and give the loaded statistics to the wrapper when you resume. See [normalization](normalization.md).

## Gate

For PPO, A2C and TRPO on cart-pole with seed 7, 2048 steps in updates of 128, a checkpoint every four updates: a run resumed from any of its checkpoints, after a save and a load, gives the same steps, the same returns and the same networks as the uninterrupted run, bit for bit (`TestResumeMatchesUninterruptedRun`). A mutation check confirmed that the test fails when the batch generator is not restored.

## Gate for dqn, sac and td3

For each of them: a run on cart-pole (dqn) or the pendulum (sac, td3) with a checkpoint every 100 steps, resumed from each of its checkpoints after a write and a read, gives the same steps, the same updates, the same returns and the same network outputs as the uninterrupted run. Tests cover the variants listed above: dqn with plain, prioritized, noisy-dueling, double with n-step, prioritized with dueling and quantiles, and KeepBest; sac with the two forms and a learned or fixed temperature; td3 with twin critics, DDPG and relabelling. A mutation check (the priorities, the temperature step count, and the policy update count not restored) makes the matching test fail.

Each of them also has a table test that changes one field of a valid checkpoint at a time (a missing or corrupt network, optimizer, random source or replay, or a size that does not match the config). Each change is refused.

## Not included

- Resuming in the middle of a rollout, or in the middle of an episode without an environment snapshot (the episode starts again).
- Saving the normalization statistics inside the checkpoint.
- Coverage: the checkpoint code is tested through the tests above; the packages `sac` (93 %), `dqn` (93 %), `td3` (83 %) and `pg` (94.9 %, in short mode) are below the 95 % target. The gaps are in older code paths (discrete SAC, the offline TD3 and the network learner blends), not in the checkpoint code.
