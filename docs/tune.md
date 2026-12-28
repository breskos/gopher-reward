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
_ = study.Write(f)                     // every trial
```

| Piece | What it does |
| --- | --- |
| `Uniform`, `LogUniform`, `Int`, `Choice` | the kinds of parameters |
| `Sampler: tune.TPE` (default) | tree-structured Parzen estimator: the best 15 % of the finished trials (at most 25) against the rest, a kernel density per parameter with widths from the gaps between neighbours, the best of 24 candidates by the ratio of the densities; the first `Startup` trials (10) are random |
| `Sampler: tune.Random` | every parameter drawn independently |
| `Prune: true` | the median rule: `Trial.Report(step, value)` returns true when the value is below the median of the finished trials' reports at that step (at least `MinTrials`), and the trial should stop |
| `Parallel` | trials run in rounds of this many |
| `Study.Write`, `Params.GoCode` | every trial as JSON, the best configuration as fields of a Go literal |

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
| DQN, cart-pole, 20,000 steps (v0.40) | `dqn.Config{LearningRate: 0.002929, BatchSize: 32, Warmup: 392, EpsilonSteps: 5704, Double: true, Tau: 0.01}` | TPE, 48 trials, six in parallel, seed 2; mean greedy return over 20 episodes on the development seeds 11 to 14; then the best eight, rounded, scored again on the seeds 1 to 8 | greedy return over 50 episodes: IQM 466 [350, 500] against 142 [132, 161]; seven seeds at 499 or 500, one (107) at 63, below every default seed; probability of improvement 0.90 [0.70, 1.00] |
| DQN with the hindsight hook, 10 × 10 grid goal, 5,000 steps (v0.40) | `dqn.Config{Hidden: []int{64, 64}, LearningRate: 0.007701, BatchSize: 64, Warmup: 1415, TargetEvery: 239, EpsilonSteps: 1360}` with seven relabelled copies (`her.Hook(e, 7, seed)`) | TPE, 40 trials, six in parallel, seed 1; success rate over 100 episodes on the development seeds 1 and 2 | success rate over 200 episodes: IQM 0.993 [0.987, 0.997], every seed between 0.975 and 1.000; the configuration of the `her` gate (four copies) between 0.430 and 0.740; probability of improvement 1.00 [1.00, 1.00] |

The SAC configuration is in `tune/sac_gate_test.go` (`tunedSAC`). It is tuned
for a short budget: it learns the swing-up in 4,000 steps, where the default
usually needs 5,000 to 6,500.

The grid-goal configuration is in `tune/grid_gate_test.go` (`tunedGrid`,
`tunedGridCopies`; gate `TestTunedGridGate`). Before its gate was declared it
was checked on the development seeds 3 to 8, which the search had not seen:
0.98 to 1.00 against 0.44 to 0.71 for the default. Against the default it has a learning rate
almost eight times larger, a target copy every 239 instead of 500 updates,
exploration over 1,360 instead of 10,000 steps and seven relabelled copies
instead of four; the search does not say which of these matters most.

The cart-pole configuration is in `tune/cartpole_gate_test.go`
(`tunedCartPole`; gate `TestTunedCartPoleGate`). It took two searches, and the
first is a warning about tuning on a few seeds:

- **First search** (40 trials, seeds 1 and 2 per trial): its best configuration
  scored 302 on those seeds against 159 for the default, and 116 against 137 on
  the seeds 3 to 8. It was a selection of lucky seeds, and it was dropped.
- **Second search** (48 trials, seeds 11 to 14 per trial, with `Tau` in the
  space): the best eight trials scored 466 to 500, all with a soft target
  update. But at 20,000 steps the final policy of a single run depends on the
  smallest change: the best trial, with its learning rate rounded to four
  digits, scored 117 to 254 on its own seeds. So the eight were scored again as
  they would be written, rounded, on the seeds 1 to 8, and the one with the
  highest mean was kept (413.6 against 142.8 for the default). Four of the
  eight had a mean of 395 or more there; the winner of the search had 140.9.

This second selection on the seeds 1 to 8 is a selection too, which is why the
claim rests on the gate's confirmation seeds alone. The gate is met, but not on
every seed: seed 107 ended at 63, below every default run. The configuration
learns faster on most seeds; it does not make DQN stable at this budget. For a
reliable result, `KeepBest` (see [dqn](dqn.md#keeping-the-best-checkpoint)) is
still the answer.
