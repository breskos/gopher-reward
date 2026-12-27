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
- the state of the environment and the observation it is in, when the environment has a snapshot;
- the action space's shape: the number of actions, the dimension of a Box, or the sizes of a multi-discrete space;
- with a `Constraint`: the cost critic and its optimizer, the multiplier, the state of its controller (the integral, the smoothed cost and whether it started) and the cost of the episode in progress.

A checkpoint is taken at the end of an update, so the rollout in progress is not part of it. Resume happens at update boundaries.

## Environments with a snapshot

An environment that implements `env.Snapshotter` saves the episode in progress. The cart-pole and the time limit (`env.TimeLimit`, when its inner environment has a snapshot) do. An environment without a snapshot, such as a wrapper from `env.ScaleObservation` or `env.NormalizeObs`, does not: the resumed run starts a new episode. The networks, the optimizers and the counters are still restored, so the run continues, but its returns differ from an uninterrupted run until the first new episode ends.

`ReadCheckpoint` checks the file: the version, the method, the action space and the sizes of the observation. The networks and the optimizer states are checked when `Resume` loads them. A checkpoint that holds an environment state, given to an environment that cannot restore one, is an error; so is a checkpoint of another method or another action space.

## What dqn, sac and td3 hold

- `dqn`: the learner (the Q-network and its target; with noisy networks the trunk, the head and the noise parameters with their optimizer), the optimizer state, the replay buffer (the transition log, or the ring and the priority tree when `Prioritized` is set), the n-step window, the episode's steps when `Relabel` is set, the best network and its score when `KeepBest` is set, and the four random sources.
- `sac`: the actor, the critics and their targets (none with CrossQ), the optimizer states, the temperature with its optimizer state (when it is learned), the replay log, the warm-up state, and the random sources.
- `td3`: the policy and its target, the critics and their targets, the optimizer states, the count of critic updates that sets when the policy is updated, the replay log, and the random sources.

- `dqn.TrainBranching`: a checkpoint of its own type, `dqn.BranchCheckpoint`, with the network and its target, the optimizer, the replay log, the action sizes and the four random sources; see [branching](branching.md#checkpoints).
- `sac` with a `Constraint`: also the cost critics and their targets with their optimizers, the multiplier, the state of its controller and the cost of the episode in progress.

A checkpoint written before the controller state was saved holds only the multiplier; it still resumes, with the controller started from that multiplier as its integral. A controller state that does not give the stored multiplier, a negative integral or multiplier, and a negative episode cost are refused.

The replay log is saved with its positions and its contents, so a resumed run samples the same transitions. The `Resume` check of the configuration refuses a checkpoint from a different network shape, a different buffer size, a different replay kind or a different learner kind.

## Normalization

`pg.Checkpoint` does not contain the statistics of `env.NormalizeObs`. Save them with `ObsStats.Write` next to the checkpoint and give the loaded statistics to the wrapper when you resume. See [normalization](normalization.md).

## Gate

For PPO, A2C and TRPO on cart-pole with seed 7, 2048 steps in updates of 128, a checkpoint every four updates: a run resumed from any of its checkpoints, after a save and a load, gives the same steps, the same returns and the same networks as the uninterrupted run, bit for bit (`TestResumeMatchesUninterruptedRun`). A mutation check confirmed that the test fails when the batch generator is not restored.

## Gate for dqn, sac and td3

For each of them: a run on cart-pole (dqn) or the pendulum (sac, td3) with a checkpoint every 100 steps, resumed from each of its checkpoints after a write and a read, gives the same steps, the same updates, the same returns and the same network outputs as the uninterrupted run. Tests cover the variants listed above: dqn with plain, prioritized, noisy-dueling, double with n-step, prioritized with dueling and quantiles, and KeepBest; sac with the two forms and a learned or fixed temperature; td3 with twin critics, DDPG and relabelling. A mutation check (the priorities, the temperature step count, and the policy update count not restored) makes the matching test fail.

Each of them also has a table test that changes one field of a valid checkpoint at a time (a missing or corrupt network, optimizer, random source or replay, or a size that does not match the config). Each change is refused.

The same property holds for the constrained runs of `pg` and `sac` with the PID controller (`TestPIDConstrainedRunResumesExactly`, `TestPIDCheckpointResumesExactly`; a mutation that restores the controller from the multiplier alone makes them fail), for multi-discrete PPO, A2C and TRPO (`TestMultiDiscreteResumeMatchesUninterruptedRun`) and for branching DQN (`TestBranchingResumeMatchesUninterruptedRun`, with checkpoints inside episodes; mutations of the episode return, the exploration source and the observation make it fail).

## Stored formats

Every saved format has a read test against a file stored in the repository
(`*/testdata/formats/`), written once by the version that introduced the
format: the checkpoints of `pg` (plain, constrained, multi-discrete, gSDE),
`dqn` (plain, every option, branching), `sac` (plain, quantile ensemble, REDQ, constraint) and
`td3`; saved bandit learners and agents; observation statistics; transition
logs; and networks in the JSON and ONNX forms of `export`. The test reads the
stored file with the current reader, checks the fields, resumes or rebuilds
from it, and compares the outputs on fixed probe inputs with the outputs
stored next to the file. Outputs are compared with a relative tolerance, so
that fused multiply-add on another architecture does not fail the test; the
files are the same bytes everywhere.

A change that breaks a reader therefore fails a test. A new format version
keeps the old files and adds new ones:

```
go test ./dqn -run Stored -count=1 -args -update-formats   # writes testdata/formats
```

`-update-formats` must come after `-args`; it writes the files of the tests
that run and then checks them. Never rewrite the files of a released version:
the 1.0 readers must load the files of the last 0.x version.

## Not included

- Resuming in the middle of a rollout, or in the middle of an episode without an environment snapshot (the episode starts again).
- Saving the normalization statistics inside the checkpoint.
- Checkpoints for the recurrent policies (`recurrent`), GAIL, ARS and the offline learners.
