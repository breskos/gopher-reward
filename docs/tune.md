# Hyperparameter search

Package `tune` (v0.31) searches a space of parameters for the configuration
with the highest value of an objective, without dependencies.

```go
space := tune.Space{
    tune.LogUniform("LearningRate", 1e-4, 1e-2),
    tune.LogUniform("Tau", 1e-3, 0.1),
    tune.Int("UpdatesPerStep", 1, 4),
    tune.Choice("BatchSize", "64", "128", "256"),
}
study, err := tune.Search(ctx, space, func(ctx context.Context, t *tune.Trial) (float64, error) {
    cfg := sac.Config{LearningRate: t.Params.Float("LearningRate"), Tau: t.Params.Float("Tau"), ...}
    return evaluate(cfg)                   // a value to maximize
}, tune.Config{Trials: 30, Parallel: 6, Seed: 1})
fmt.Print(study.Best.Best().GoCode())      // LearningRate: 0.0023, ...
_ = study.WriteJSON(f)                     // every trial
```

| Piece | What it does |
| --- | --- |
| `Uniform`, `LogUniform`, `Int`, `Choice` | the kinds of parameters |
| `Sampler: tune.TPE` (default) | tree-structured Parzen estimator: the best 15 % of the finished trials (at most 25) against the rest, a kernel density per parameter with widths from the gaps between neighbours, the best of 24 candidates by the ratio of the densities; the first `Startup` trials (10) are random |
| `Sampler: tune.Random` | every parameter drawn independently |
| `Prune: true` | the median rule: `Trial.Report(step, value)` returns true when the value is below the median of the finished trials' reports at that step (at least `MinTrials`), and the trial should stop |
| `Parallel` | trials run in rounds of this many |
| `Study.WriteJSON`, `Params.GoCode` | every trial as JSON, the best configuration as fields of a Go literal |

**Reproducible.** A search gives the same trials for the same seed, also in
parallel: each round of `Parallel` trials is chosen from the trials of the
rounds before it, never from a trial still running. The objective must be
reproducible too, for example by training with a fixed seed (`Trial.Seed` is
one derived from the search's seed). The search maximizes; return the negative
of a loss.

**Measured (v0.31).** On a toy objective with a log-uniform, a uniform, an
integer and a choice parameter (optimum 1), TPE found 0.995 of the optimum in
100 trials (IQM over ten confirmation seeds, every seed at 0.98 or more);
random search with the same trials reached 0.63 to 0.98.

## Tuned configurations

| Learner and task | Configuration | Found with | Result on the confirmation seeds 101 to 110 |
| --- | --- | --- | --- |
| SAC, pendulum, 4,000 steps | `sac.Config{LearningRate: 0.002254, Tau: 0.008371, UpdatesPerStep: 3, Warmup: 917, BatchSize: 256}` | TPE, 30 trials, six in parallel, seed 1; mean return over 20 episodes on the development seeds 1 and 2 | deterministic return after 4,000 steps: median −156.7 against −263.4 for the default; every tuned seed between −159.5 and −154.8, the default between −624.8 and −188.3; probability of improvement 1.00 [1.00, 1.00] |

The configuration is in `tune/sac_gate_test.go` (`tunedSAC`). It is tuned for
a short budget: it learns the swing-up in 4,000 steps, where the default
usually needs 5,000 to 6,500. Tuned configurations for cart-pole and the grid
goal are not done yet.
