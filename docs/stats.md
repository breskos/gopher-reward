# Evaluation across seeds

A result from one seed can pass or fail a gate by chance. A mean over three runs can hide one run that failed completely. The package `stats` judges an algorithm on several tasks and several seeds, and reports what the spread of the runs supports.

Package: `github.com/breskos/gopher-reward/stats`. It has no dependencies.

## The score matrix

Every function takes a `stats.Scores`: one row per task, one column per run (seed). Every row has the same number of runs, and every score is finite. `Scores.Validate` checks this and names the bad row.

```go
scores := stats.Scores{
	{-180, -175, -190, -170, -185}, // pendulum, five seeds
	{498, 500, 500, 462, 500},      // cart-pole, five seeds
}
```

## What is reported

| Function | Answers | Notes |
| --- | --- | --- |
| `IQM(values)` | the interquartile mean of a list of values | the mean of the middle half after sorting; a quarter is cut from each end |
| `AggregateIQM(s)` | the interquartile mean of all runs of all tasks | one number for the whole matrix |
| `BootstrapIQM(s, opt)` | the same with a 95 % interval | the interval resamples the runs of each task on their own |
| `Bootstrap(s, stat, opt)` | any statistic with a stratified interval | `stat` gets a matrix of the same shape |
| `Profile(s, thresholds)` | the share of runs above each threshold | a performance profile |
| `ProfileBand(s, thresholds, opt)` | the profile with its band | the band comes from the same resampling |
| `ProbabilityOfImprovement(x, y)` | how often algorithm x beats y | averaged over the tasks; a tie counts half |
| `Normalize(score, baseline, optimum)` | a score on a scale from 0 (baseline) to 1 (optimum) | use it before the profile and the gap when the tasks have different scales |
| `OptimalityGap(normalized)` | the mean shortfall below the optimum | 0 means every run reached the optimum |

The bootstrap resamples and the profile bands take an `Options` value. Its zero values mean 2000 resamples, a 95 % level and seed 0, and the seed makes the result reproducible.

## Example

```go
iv, err := stats.BootstrapIQM(scores, stats.Options{Seed: 1})
if err != nil {
	return err
}
fmt.Printf("IQM %.1f, 95 %% interval [%.1f, %.1f]\n", iv.Point, iv.Low, iv.High)
```

## How to read the intervals

- The interval is a percentile bootstrap over the runs. With five runs per task it is wide, and it should be: five runs say little more than that.
- A gate that compares two algorithms should look at `ProbabilityOfImprovement` and the two intervals together. Overlapping intervals mean the data do not separate the two.
- The resampling keeps the number of runs per task. A task with one lucky run stays a task with one lucky run; it does not gain runs.

## Gate

The interval of `BootstrapIQM` contains the true interquartile mean in 90 to 99 % of 200 synthetic experiments with four tasks and five runs each (`TestBootstrapIntervalCoverage`). The measured share is 92.5 %.

## Not included

Plots. The output is numbers and plain text, which keeps the package free of dependencies.
