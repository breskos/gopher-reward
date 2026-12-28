# Performance

This page reports what the library costs, how it was measured, and what changed in v0.15. The numbers are from one machine: Apple silicon with 12 logical processors, Go 1.27, macOS. The machine was shared with other workloads during the runs, so steps per second vary by about ±20 % between runs. Allocation counts do not vary, and they are the reliable measure here.

Comparisons with other frameworks are not part of the repository; they are kept outside it.

## What is measured

- **Benchmarks** (`bench_test.go` in each package): environment steps, the replay log (`Append`, `Sample`, `SampleInto`), the sum tree behind prioritized replay, and training runs of every algorithm (`steps/s` and allocations per run).
- **Allocation budgets** (`budget_test.go`): a test fails when a training run allocates more per environment step than its budget. The count is taken on one processor (`internal/budget`). Up to gopher-learn v0.15 the networks split large layers over goroutines that each allocated, so the count depended on the core count of the machine; since v0.21 it does not (see v0.41 below).
- **Exactness**: every change in this version left the training results unchanged. For each algorithm (SAC, discrete SAC, TD3, DQN, PPO, GRU and LSTM recurrent PPO) the returns of a seeded run were compared bit for bit with the previous commit.

Run them with:

```bash
go test -run xxx -bench . -benchtime=1x ./dqn/ ./sac/ ./td3/ ./pg/ ./recurrent/
go test -run TrainingAllocationBudget ./dqn/ ./sac/ ./td3/ ./pg/ ./recurrent/
go test -run AllocationBudget ./pg/ ./ars/ ./her/
```

## Allocations: what changed in v0.15

Allocations per environment step of a training run. The first two columns are from the benchmarks with all processors (as `go test -bench` reports them, which includes the goroutines of the batch arithmetic). The last column is the budget, measured on one processor.

| Algorithm (benchmark settings) | Before, all processors | After, all processors | Budget, one processor |
|---|---|---|---|
| DQN, cart-pole, 5,000 steps (default warm-up) | 273 | 70 | 20 (measured 12.6, warm-up 500) |
| SAC, pendulum, 3,000 steps (default warm-up) | 2,070 | 530 | 320 (measured 236, warm-up 500) |
| TD3, pendulum, 3,000 steps (default warm-up) | 1,043 | 400 | 300 (measured 225, warm-up 500) |
| PPO, cart-pole, 20,000 steps | 47 | 33 | 20 (measured 12) |
| Recurrent PPO (GRU), cart-pole, 20,000 steps | 88 | 33 | 50 (measured 33) |

On one processor the counts are lower, because the goroutines are gone: DQN drops from 70 to 12.6 per step. The budget tests use one processor for that reason, so they do not depend on the core count of the machine.

The environment step allocates two objects (the observation and the step record) for cart-pole, pendulum and mountain car, and the budget test holds it there.

The main sources of allocations were:

1. **Replay sampling** cloned every transition of a batch: 385 allocations per batch of 128. `transition.Log.SampleInto` copies into a batch that the training loop reuses. Sampling takes 2.0 µs instead of 7.5 µs and allocates nothing.
2. **Per-sample network evaluation**: the training loops called `Predict` for every sample of a batch, and each call allocates a fresh slice per layer. `internal/infer` keeps one `nn.Predictor` per network (gopher-learn's allocation-free predictor), used by SAC, discrete SAC, TD3, DQN (plain network) and PPO. Where a result is kept across calls, it is copied first.
3. **SAC and TD3 update buffers**: the squashed actions, the noise, the critic inputs and the actor outputs were allocated per sample. They are now buffers sized once per update, with the same random-number order and arithmetic.
4. **Recurrent cells**: the forward pass allocated the gates of every step separately, and the backward pass allocated its gradient vectors every step. Each episode now uses one buffer for its gates and states, and the backward pass reuses its vectors.

## Throughput

Environment steps per second, median of three interleaved runs of the previous commit and of this version (the same machine, the same benchmark files):

| Algorithm | Before | After | Change |
|---|---|---|---|
| DQN, cart-pole | 5,712 | 5,696 | none measured |
| SAC, pendulum | 694 | 755 | +9 % |
| Discrete SAC, cart-pole | 1,083 | 1,010 | −7 %, within the run-to-run spread |
| TD3, pendulum | 1,081 | 1,229 | +14 % |
| PPO, cart-pole | 13,232 | 15,351 | +16 % |
| Recurrent PPO (GRU), cart-pole | 19,851 | 21,478 | +8 % |

The gains in throughput are smaller than the allocation gains, and on this machine they are within the noise for DQN and discrete SAC. Allocation is not the main cost of these training loops; the profile below explains where the time goes.

Replay micro-benchmarks (`go test -bench . ./transition/ ./envs/ ./internal/sumtree/`):

| Operation | Time | Allocations |
|---|---|---|
| `Log.Append` (4 state values; v0.40, a full log) | 40–45 ns (105–150 before) | 0 (3 before) |
| `Log.Sample`, batch 128 from 100,000 | 7.5 µs | 385 |
| `Log.SampleInto`, batch 128 from 100,000 | 2.0 µs | 0 |
| Sum tree update, 100,000 leaves | 70–80 ns | 0 |
| Sum tree sample, 100,000 leaves | 15–20 ns | 0 |
| Cart-pole step | 40–90 ns | 2 |
| Pendulum step | 55–70 ns | 2 |
| Mountain car step | 40–55 ns | 2 |

## Profile findings

A CPU profile of TD3 on the pendulum (`go test -bench TrainPendulum -cpuprofile`) puts most samples into `runtime.pthread_cond_wait` and `pthread_cond_signal`. These are goroutine hand-offs in `gopher-learn/nn` (`parallel`), which splits every layer of a batch above a work threshold over `GOMAXPROCS` goroutines. The hand-off costs time, but it also buys time: on DQN the median is about 4,585 steps/s with all 12 processors and about 4,013 with one. So the default stays. The remaining allocations of the batch arithmetic were these goroutines (about 65 per step for DQN on twelve processors); gopher-learn v0.21 removed them with a persistent worker pool (see v0.41 below).

Where the time goes in the training loops, in order: the batch forward and backward passes of `nn` (`dot`, `axpy`, `forwardRows`, `gradientRows`); the single-observation predictions of the loops, which are now allocation-free but still computed one sample at a time; and the environment step, which is a few dozen nanoseconds and negligible.

## v0.40: the trunk-and-head learner and the log

- **Trunk-and-head learner of DQN** (dueling, quantile, categorical and noisy variants): it called `Predict` per sample and allocated the values, targets and gradients of every sample. It now predicts through `internal/infer` and keeps its buffers between updates. The arithmetic is the same: a Rainbow, a categorical Rainbow, a dueling-double and a masked quantile run gave the same values, bit for bit, before and after. Per environment step on one processor, 3,000 steps of cart-pole: Rainbow 565 → 24.5 allocations, categorical Rainbow 769 → 24.5, dueling 440 → 20.7. `TestVariantAllocationBudget` holds them at 35.
- **`Log.Append`**: a full log copies a new transition into the storage of the one it drops, which no caller can hold, since every way out of the log copies. Appending to a full log takes 40 to 45 ns with no allocation, against 105 to 115 ns and three allocations before (`BenchmarkLogAppend`, `BenchmarkLogAppendFull`). A log that is not yet full still copies each transition once.

The throughput did not change measurably. Three interleaved runs of `BenchmarkTrainCartPoleRainbow` (5,000 steps) gave 285, 269 and 271 steps a second before and 270, 264 and 262 after; the plain learner, whose code did not change, ran at 4,100 to 5,230 in the same runs. As for the plain learner, the batch arithmetic of `nn` is where the time goes, not the allocations.

## v0.41: the worker pool of gopher-learn v0.21

gopher-learn v0.21 keeps a persistent pool of workers for the batch arithmetic, in place of goroutines started per batch. The results are the same bit for bit: a DQN, Rainbow, PPO, SAC, CrossQ, TD3 and recurrent run gave the same values with v0.15 and v0.21. Allocations per environment step, the budget settings above (warm-up 500), with one and with twelve processors:

| Run | v0.15, one processor | v0.15, twelve | v0.21, one | v0.21, twelve |
| --- | --- | --- | --- | --- |
| DQN, cart-pole, 5,000 steps | 12.6 | 77.6 | 12.6 | 12.6 |
| SAC, pendulum, 3,000 steps | 235.5 | 660.7 | 235.5 | 235.5 |
| TD3, pendulum, 3,000 steps | 224.6 | 498.9 | 224.6 | 224.6 |
| PPO, cart-pole, 20,000 steps | 12.2 | 32.8 | 12.2 | 12.2 |

A run now allocates as much on twelve processors as on one. The budgets stay on one processor; `TestSeveralProcessorsAllocateNoMore` (`dqn`) checks that four processors add less than half an allocation per step, so the pool cannot regress unseen.

## Not yet done

Nothing from the earlier lists: the per-goroutine allocations of the batch arithmetic are gone with gopher-learn v0.21 (above).

## Budgets of v0.17 to v0.19

| Run | Per environment step | Budget | Measured with |
| --- | --- | --- | --- |
| TRPO, pendulum, rollouts of 512 | 15.3 | 23 | `TestTRPOAllocationBudget` |
| ARS, pendulum, 4 directions | 4.3 | 7 | `TestARSAllocationBudget` |
| HER hook, k = 4, on top of TD3 | +27.6 | 40 | `TestHookAllocationBudget` |
| HER hook, k = 4, on top of DQN, 10 × 10 grid | +34.1 | 40 | `TestDQNHookAllocationBudget` |

The HER rows are the differences between a learner with the hook and the same learner without it, because TD3 itself allocates about 255 per step on the point environment; its own budget is in the TD3 table above.
