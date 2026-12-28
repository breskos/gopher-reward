# Temporal context: stacked observations

A policy that sees only the current observation cannot act on what came before. `env.Stack` gives it the last `k` observations, oldest first, concatenated. The wrapper is an ordinary environment, so every algorithm that takes an `env.Env` can use it.

## Example

```go
e, _ := envs.NewCartPole(nil)
stacked, err := env.Stack(e, 4) // the last four observations
if err != nil {
	log.Fatal(err)
}
res, err := dqn.Train(ctx, stacked, dqn.Config{TotalSteps: 80_000, Double: true, Tau: 0.01, LearningRate: 1e-3, Seed: 1})
```

## Behaviour

- After a reset the history is filled with the first observation, so the first steps do not see zeros.
- The observation space is the box of `k` copies of the inner bounds. The inner environment must have a Box observation space.
- A step returns the stacked observation; the rewards and the flags `Terminated` and `Truncated` are unchanged.

## Evidence

`dqn/recall_test.go` has a two-step task that needs memory: a bit is shown at the start, and the second step pays for matching it. On 400 greedy episodes, DQN scores 0.487 without stacking (chance) and 1.000 with the last two observations.

## Recurrent policies

The `recurrent` package has a GRU and an LSTM with backpropagation through time over whole episodes, and PPO with clipping and GAE for them (`recurrent.Train`, `Config.Cell`). Both are checked against numerical gradients. See the memory test below for what they solve.

## Recurrent DQN

`recurrent.TrainDQN` (v0.35) learns a recurrent Q-network for a discrete action
space with sequence replay. Whole episodes are stored (at most
`BufferEpisodes`), and each update replays `BatchSize` windows of `SeqLen`
steps (default 40). The recurrent state of a window starts at zero `BurnIn`
steps earlier (default 20, or at the episode's start) and is warmed up over
them without a loss. The targets are double-Q targets from a target network
copied every `TargetEvery` updates, with the value rescaling
`h(x) = sign(x)(√(|x|+1) − 1) + 0.001x` unless `NoRescale` is set. Exploration
is epsilon-greedy, falling linearly over `EpsilonSteps`.

```go
res, err := recurrent.TrainDQN(ctx, e, recurrent.DQNConfig{TotalSteps: 100_000, Seed: 1})
sum, err := eval.RunStateful(ctx, test, res.Policy(), eval.Config{Episodes: 500, Seed: 1001}) // sum.MeanReturn is the accuracy
```

By default a window starts with a zero state, and the gradient also flows back
through the burn-in steps; both differ from the published method. On
`envs.DelayedCue` with delay 30, recurrent DQN answered every cue after 100,000
steps on nine of ten confirmation seeds (seed 103 stayed at chance);
feed-forward DQN without stacked observations stayed at chance on all ten (IQM
0.48). See [gates](gates.md).

### Stored state (experimental)

`DQNConfig.StoredState` (v0.40) keeps the recurrent state before every step
while acting and starts the burn-in of a replayed window from the state stored
at its first step, as the published method does. The online and the target
network both start from it; no gradient flows into it. The stored state comes
from the network at the time of acting, so it is stale by the time it is
replayed, and the burn-in moves it towards the state of the current network.
The checkpoint stores the states with the episodes; a checkpoint with states
resumes only with `StoredState`, and one without them only without.

The tests check that a pass from a stored state equals stepping the cell from
it, that the gradient through the window matches a numerical gradient, that the
stored states are the ones the actor had, and that a run resumes bit for bit.
There is no claim that it learns better. On `envs.DelayedCue` with delay 100
(200,000 steps, development seeds 1 to 3) recurrent DQN stayed at chance with
and without it (0.504 on all three): the stored state carries the cue only if
the network has learned to encode it, and a window that does not reach back to
the cue step gives no gradient to learn that encoding.

## Checkpoints

`Config.CheckpointEvery` (updates) and `DQNConfig.CheckpointEvery` (episodes) take checkpoints; `recurrent.Resume` and `recurrent.ResumeDQN` continue from them, bit for bit. The checkpoint of recurrent DQN holds its replay of whole episodes. See [checkpoints](checkpoints.md#what-ars-offline-and-recurrent-hold-v039).

## Not yet

- **ONNX export of recurrent layers** (v0.14): `export.SaveGRU` and `export.SaveLSTM` write the GRU and LSTM with their states as inputs and outputs; see [tooling](tooling.md#recurrent-layers). The recurrent PPO in the `recurrent` package works on discrete and on continuous actions.

See [the roadmap](../ROADMAP.md#v060--temporal-context-stacked-states-and-recurrent-policies).

## Memory test with a delayed cue

`envs.DelayedCue` shows a cue (-1 or +1) at the first step only and asks for it at step `delay`. The answer is the only reward. On 500 greedy episodes with delay 5:

| Method | Stack or memory | Accuracy |
|---|---|---|
| DQN | 1 observation | 0.516 |
| DQN | stack 2 | 0.516 |
| DQN | stack 4 | 0.516 |
| DQN | stack 6 | 1.000 |
| Recurrent policy | GRU, no stack | 1.000 |

With delay 30, DQN with stack 8 is at chance (0.516) and with stack 31 it solves the task (1.000). The stack must cover the delay.

Recurrent PPO without stacking, 500 greedy episodes, seed 1: GRU delay 5 1.000, LSTM delay 5 1.000, GRU delay 30 1.000, LSTM delay 30 1.000.

```go
res, err := recurrent.Train(ctx, e, recurrent.Config{TotalSteps: 400000, Cell: "lstm", Seed: 1})
sum, err := eval.RunStateful(ctx, test, res.Policy(), eval.Config{Episodes: 500, Seed: 77}) // sum.MeanReturn is the accuracy
```

Tests: `envs/memory_quality_test.go` (stacked DQN) and `recurrent/delayed_cue_test.go` (recurrent PPO, GRU and LSTM). Both are skipped with `-short`.
