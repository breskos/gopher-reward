# Checkpoints and resume

A long training run can be interrupted: a deploy, a timeout, a machine restart. A checkpoint keeps what the run needs to go on, and `pg.Resume` continues from it. A resumed run makes the same updates as a run that was never interrupted, if the environment can save its state.

Package: `github.com/breskos/gopher-reward/pg`.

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

## Normalization

`pg.Checkpoint` does not contain the statistics of `env.NormalizeObs`. Save them with `ObsStats.Save` next to the checkpoint and give the loaded statistics to the wrapper when you resume. See [normalization](normalization.md).

## Gate

For PPO, A2C and TRPO on cart-pole with seed 7, 2048 steps in updates of 128, a checkpoint every four updates: a run resumed from any of its checkpoints, after a save and a load, gives the same steps, the same returns and the same networks as the uninterrupted run, bit for bit (`TestResumeMatchesUninterruptedRun`). A mutation check confirmed that the test fails when the batch generator is not restored.

## Not included

- `dqn`, `sac` and `td3`: their replay logs are not saved yet, so checkpoints are not offered for them.
- Resuming in the middle of a rollout.
- Saving the normalization statistics inside the checkpoint.
