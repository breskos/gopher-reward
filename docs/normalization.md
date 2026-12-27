# Observation normalization

A policy sees its observations as numbers. When they are large, or far from zero, the first layer of the network starts with large activations and the gradients follow. Normalization centres each element and scales it by its running standard deviation, and clips the result. The statistics are kept with the policy, so that serving uses exactly the scale that training used.

Package: `github.com/breskos/gopher-reward/env`.

![Observation normalization](img/normalization.svg)

## Use

```go
stats, err := env.NewObsStats(e.ObservationSpace().(space.Box).Dim())
if err != nil {
	return err
}
learning, err := env.NormalizeObs(e, stats, 0) // 0: clip at 10
if err != nil {
	return err
}
res, err := pg.Train(ctx, learning, pg.Config{Method: pg.PPO, TotalSteps: 100000, Seed: 1})
if err != nil {
	return err
}

// save the policy and the statistics together
var buf bytes.Buffer
if err := stats.Save(&buf); err != nil {
	return err
}
```

Serving loads the statistics, freezes them, and wraps the same kind of environment:

```go
stats, err := env.ReadObsStats(file)
if err != nil {
	return err
}
stats.Freeze() // serving must not learn from its own traffic
serving, err := env.NormalizeObs(e, stats, 0)
```

## What it does

- `NormalizeObs` wraps an environment with a `Box` observation space. Every observation it returns is first added to the statistics (unless they are frozen), then centred, divided by the standard deviation and clipped to ±`clip`. The observation space of the wrapper is the box [−clip, clip] in every element.
- `ObsStats` keeps the running mean and variance with Welford's update. It is exact for any number of observations and avoids the loss of precision a plain sum of squares has over long runs.
- The standard deviation is 1 while it is undefined: with fewer than two observations, or for an element that never changes. Such an element is centred and not scaled.
- `Merge` combines statistics of several environments exactly. Each goroutine keeps its own `ObsStats`, and the statistics are merged where the goroutines wait for each other. An `ObsStats` is not safe for concurrent use.
- `Write` writes versioned JSON; `ReadObsStats` checks the version, the sizes and that every value is finite. A frozen state is not saved; the loader decides whether to freeze.

## Two things to know

- The observation is added before it is normalized. With very few observations the first value sets its own scale and is then small after normalization. Let the statistics see some data before serving, or start training with the first few hundred steps as warm-up.
- The statistics describe the data the environment produced. If the environment changes (a new sensor, a new unit), the statistics must be recomputed; the frozen statistics of the old data would keep the old scale.

## Gate

Cart-pole with its observations multiplied by 1000, PPO for 100,000 steps, seeds 1 to 3, greedy evaluation over 100 episodes (`TestObservationNormalizationGate`, skipped under `-short`):

| Seed | Unscaled | Scaled, without normalization | Scaled, with normalization (frozen) |
| --- | --- | --- | --- |
| 1 | 500.0 | 500.0 | 500.0 |
| 2 | 500.0 | 500.0 | 500.0 |
| 3 | 500.0 | 495.1 | 500.0 |

The gate had two clauses, written before the measurement:

- **Not met:** without normalization the scaled cart-pole does not reach 500 on any seed. It does on seeds 1 and 2 and almost on seed 3. A scale of 1000 is not hard enough for this network. The test records the result and does not fail on it.
- **Met:** with normalization the result is 90 % of the unscaled run or better on every seed, and it equals the unscaled run.

### Second gate: the shifted inputs (declared before the run)

The first clause is a property of the test setup, not of the normalization, so it is kept as recorded and not changed. A second gate was declared with a harder input: the cart-pole observations shifted by +100 (`TestObservationOffsetGate`, skipped under `-short`). Its clauses were fixed before the run: PPO for 100,000 steps on seeds 1 to 3; without normalization the greedy return is below 500 on every seed; with normalization, frozen after training, it is at least 90 % of the unshifted run on the same seed. Seeds 1 and 2 had been looked at once before (the exploratory numbers below); seed 3 had not.

| Seed | Unshifted | Shifted, without normalization | Shifted, with normalization (frozen) |
| --- | --- | --- | --- |
| 1 | 500.0 | 63.6 | 500.0 |
| 2 | 500.0 | 29.3 | 500.0 |
| 3 | 500.0 | 71.8 | 500.0 |

Both clauses are met on all three seeds.

### An additional, exploratory measurement

The first clause pointed to a harder case: the inputs are shifted, not only scaled. This measurement was made after the gate, on seeds 1 and 2 only, and is not a gate:

| Seed | Inputs shifted by +100, without normalization | With normalization (frozen) |
| --- | --- | --- |
| 1 | 63.6 | 500.0 |
| 2 | 29.3 | 500.0 |

This measurement led to the second gate above, which was declared before its own run.

### Version 2 of the scaling gate: unequal scales (method 2)

Scaling every input by the same factor did not need normalization. Scaling them unequally does: on the development seeds 21 to 24, with the cart's position and velocity times 1000 and the pole's angle and angular velocity times 0.001, PPO reached about 40 without normalization and 500 with it. Version 2 of `TestObservationNormalizationGate` was declared on that setting before its run, under method 2 ([gates](gates.md)): on the seeds 101 to 110, without normalization the return IQM is at most 490, with it (frozen) at least 0.9 of the unscaled run.

Both clauses are met: without normalization IQM 40.8 [39.7, 41.8], every seed; with it the return of the unscaled run on every seed (ratio 1.00).

## Not included

- Normalization of rewards by running statistics. `reward.NewNormalizer` (v0.1) does that already.
- Normalization inside the algorithms. It is applied by the wrapper, so the same algorithms work with and without it.
