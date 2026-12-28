# API review before v1.0

A review of every exported name of the public packages (22 packages, about 3,600 lines of `go doc -all`), done on 2026-12-27 against `main` at v0.37-dev. It looks for what a user of a 1.0 API notices: names that mean different things in different packages, the same thing done in different ways, and parts of the API that tie the module to something it does not control. Each finding has a proposal and says whether the change breaks callers.

**Status (v0.38).** Proposals 2 to 9 are done, without deprecated aliases, since there has been no tagged release; the [change log](../CHANGELOG.md) has the migration table. `recurrent.Evaluate` became `eval.RunStateful` with `Result.Policy()`; the receiver names of `bandit` were already one per type and stay. Proposal 1 is decided (2026-12-28): gopher-reward v1.0 builds on gopher-learn v0.21.0, a tagged release, without waiting for gopher-learn v1.0; the accepted risk is that a breaking change of `nn.Network` in gopher-learn would need a new major version of gopher-reward. The package `gail`, named below, was removed in v0.39. The text below is the review as it was written.

## What is already consistent

- Every learner has `Train(ctx, …, cfg Config) (*Result, error)`; every `Config` takes its defaults from zero fields, checks itself and returns an error rather than panicking.
- Every checkpoint is `(*Checkpoint).Write(w)` and `ReadCheckpoint(r)`, versioned JSON, with `HasEnvState`, and resumes through `Resume`.
- Every constructor of an environment, space and reward is `NewX(…) (X, error)` and checks its arguments.
- About 90 % of the error messages start with the package name (`dqn: …`), most of the rest wrap an error that does, and they say what to do; the agent, space and metrics packages have sentinel errors for the conditions a caller handles.
- `Seed` is a field of every configuration, and the same seed gives the same run on one platform.
- Context: every training call takes a `context.Context` first and stops on cancellation, with two exceptions: `ope.FQE` and `recurrent.Evaluate` (findings 8 and 9).

## Findings, most important first

### 1. Types of gopher-learn in the public API (decide before 1.0)

`*nn.Network` from gopher-learn appears in 25 exported places of seven packages: `pg.Result.Actor`, `dqn.Result.Q`, `pg.Greedy(actor *nn.Network)`, `export.WriteNetwork`, and others. gopher-learn is at v0.15. A breaking change there would be a breaking change of gopher-reward 1.x, which semantic versioning does not allow.

Proposal, one of:
- **a.** Tag gopher-learn v1.0 first, with at least `nn.Network` and the optimizer state stable. This is the smaller change and keeps the API as it is.
- **b.** Hide the network behind a type of this module (`policy.Network` with `Predict`, `Clone` and the export hooks). This decouples the modules but touches every learner.

Recommended: a.

### 2. Progress reports: three learners have them, five do not (additive)

`pg.Train`, `ars.Train` and `gail.Train` take a `progress func(Iteration)` argument. `dqn`, `sac`, `td3`, `recurrent` and `offline` report nothing while they train; their results only hold the returns afterwards. That is also why the metrics guide says that the training loops do not export their progress.

Proposal: add `Progress func(Iteration)` to the `Config` of every learner (nil reports nothing), with an `Iteration` per package that holds at least `Steps`, `Episodes` and `MeanReturn`, and the package's own losses. Keep the positional argument of `pg`, `ars` and `gail` for one version, then remove it in favour of the field. Additive for five packages, breaking for three after the alias version.

### 3. Policies are taken from a result in four different ways (additive)

| Package | Greedy or deterministic policy |
| --- | --- |
| `pg` | `pg.Greedy(res.Actor)`, `pg.Mean(res.Actor, box)`, `pg.MultiGreedy(res.Actor, sizes)` |
| `dqn` | `dqn.Greedy(res.Q)`, `dqn.BranchGreedy(res.Q, sizes)` |
| `sac`, `td3` | `sac.Deterministic(res)` (takes the result) |
| `ars` | `res.Policy()` (a method) |
| `offline` | `res.Policy(obs)` (the method *is* the policy), `Cloned.Act(obs) ([]float64, error)` |

A user has to know the action space and the package to get the policy they deploy.

Proposal: every result gets `Policy() eval.Policy`, the policy a user deploys: greedy for discrete actions, the mean for a Gaussian, the deterministic actor for SAC and TD3, the per-dimension choice for multi-discrete actions. The free functions stay as building blocks. `offline.ContinuousResult.Policy(obs)` becomes `Act(obs)`, so that `Policy()` can mean the same as elsewhere (breaking, with an alias version).

### 4. `Policy` names two different things (breaking)

`eval.Policy` and `ope.Policy` have the same signature, `func([]float64) []float64`. The first returns an action, the second the probabilities of every action. A caller can pass one where the other is expected, and the compiler cannot tell.

Proposal: rename `ope.Policy` to `ope.Probabilities` (and its parameters `target`), keeping `ope.Policy` as a deprecated alias for one version.

### 5. Save, Load, Write, Read and Encode mean different things (breaking, with aliases)

| Today | Takes |
| --- | --- |
| `bandit.Save(l, w)`, `bandit.Load(r)` | a writer, a reader |
| `(*agent.Agent).Save(w)`, `agent.Load(r, cfg)` | a writer, a reader |
| `(*env.ObsStats).Save(w)`, `env.LoadObsStats(r)` | a writer, a reader |
| `transition.Save(path, l)`, `transition.Load(path)` | a file path |
| `(*transition.Log).Encode(w)`, `transition.Decode(r)` | a writer, a reader |
| `export.SaveNetwork(path, n)`, `export.LoadNetwork(path)` | a file path |
| `export.WriteNetwork(w, n)`, `export.ReadNetwork(r)` | a writer, a reader |
| `(*Checkpoint).Write(w)`, `ReadCheckpoint(r)` | a writer, a reader |
| `space.Box.Encode(x)` | a value, returns the network input |

Proposal, one rule for the whole module: **`Write(w)` / `Read…(r)` for an `io.Writer` and an `io.Reader`; `Save(path)` / `Load(path)` only for file paths.** That gives:

- `bandit.Write(l, w)`, `bandit.Read(r)`;
- `(*agent.Agent).Write(w)`, `agent.Read(r, cfg)`;
- `(*env.ObsStats).Write(w)`, `env.ReadObsStats(r)`;
- `(*transition.Log).Write(w)`, `transition.Read(r)`;
- `export.WriteNetwork(w, n)`, `export.WriteGRU`, `export.WriteLSTM` (the current `export.WriteNetwork`, `export.WriteGRU` and `export.WriteLSTM` read like constructors).

The checkpoints already follow the rule. `space.…Encode` keeps its name: it encodes a value as network input, not a file. The old names stay as deprecated wrappers for one version.

### 6. The same setting has different names (breaking, with aliases)

- **Soft target update:** `dqn.Config.TargetTau`, but `Tau` in `sac`, `td3` and `offline`. Proposal: `dqn.Config.Tau`.
- **Training length:** `TotalSteps` in the online learners and in `td3.TrainOffline`, where it counts gradient steps; `Steps` in the `offline` configurations, where it also counts gradient steps. Proposal: `TotalSteps` everywhere, documented as environment steps online and gradient steps offline.
- **Rollout length:** `pg.Config.Rollout` counts steps, `recurrent.Config.EpisodesPerUpdate` counts episodes. Both names are clear; no change.

Go has no field aliases, so a renamed field breaks callers. The rename belongs in the last 0.x version, with a line in the changelog for each field.

### 7. Exported helpers that are internals (breaking)

`dqn.Targets`, `dqn.HuberGradient` and `rollout.Normalize` are steps inside the learners, exported because tests and the guides use them. Every exported name is a promise for all of 1.x.

Proposal: move them to `internal/`, or keep them and document them as stable. Recommended: move `dqn.Targets` and `dqn.HuberGradient`; keep the package `rollout` (a building block for one's own policy-gradient loop) but say so in its package comment.

### 8. `recurrent.Evaluate` duplicates `eval.Run` (additive)

`recurrent.Evaluate(e, pol, episodes, seed)` has no context and returns only the mean, while `eval.Run(ctx, e, p, cfg)` returns a `Summary`. A recurrent policy needs its state between steps, which `eval.Policy` has no place for.

Proposal: `recurrent.Policy` gets an adapter that keeps the state and resets it at `Reset`, so that `eval.Run` works for it; `Evaluate` stays as a shortcut.

### 9. Smaller points

- **Package name of the module root.** The root package is `reward`, the module path ends in `gopher-reward`. Callers write `reward "github.com/breskos/gopher-reward"` or rely on the package comment. That is common for paths with a hyphen and needs no change; the README shows the import.
- **Constructors with positional parameters next to a `Config`.** `bandit.NewEpsilonGreedy(cfg, epsilon)`, `NewLinUCB(cfg, alpha)`, `NewThompson(cfg, scale)`. Readable and checked; no change.
- **Positional argument lists** of `her.Collect`, `her.Success` and `gail.Collect` (`episodes int, seed uint64`) differ from `eval.Config`. No change; the number of arguments is small.
- **Receiver names** in `bandit` differ between methods of one type (`b` and `e`), which shows in `go doc`. Cosmetic; fix with the renames.
- **Errors.** Learners have no sentinel errors; an invalid configuration is a formatted error. Proposal (additive): `ErrConfig` per package, wrapped by every configuration error, so that a service can tell a bad configuration from a failed run with `errors.Is`.
- **`ope.FQE` has no context.** It fits a Q-function for `cfg` iterations and cannot be cancelled. Proposal (breaking): `FQE(ctx, data, target, cfg)`.
- The package `export` reports its errors as `onnx: …`, not `export: …`. Proposal: `export: …` (message text only, not breaking).

## Packages added after the review (v0.28 to v0.37)

The packages and learners added afterwards follow the conventions above, with
these differences, which the proposals cover:

- `async.Train` takes a constructor `func() (env.Env, error)` instead of an
  environment, because every actor needs its own; `async.Greedy(res.Actor)`
  matches `pg.Greedy`. With proposal 3 it would be `res.Policy()`.
- `recurrent.TrainDQN` returns a `DQNResult` with a `Policy` field, as
  `recurrent.Train` does; `tune.Study.Best.Best()` returns the parameters.
- `bandit.Interval.Act` returns an `IntervalChoice` and no error, since a
  choice over an interval cannot fail; `bandit.FeatureLearner.Act` returns an
  error for candidates of the wrong size, as `bandit.Learner` does.
- `offline.MARWIL` uses `Steps`, as the other offline learners (proposal 6).
- `pg.Config.GSDE` adds `Result.SDELogStd`; a checkpoint with it has the
  optional field `sde`, so the checkpoint format stays version 1.

## Summary of the proposals

| # | Change | Breaks callers | Recommended for |
| --- | --- | --- | --- |
| 1 | gopher-learn v1.0 before gopher-reward v1.0 | no | decided: v1.0 on gopher-learn v0.21.0, risk accepted |
| 2 | `Config.Progress` for every learner | no (yes for `pg`, `ars`, `gail` after one version) | last 0.x |
| 3 | `Result.Policy()` for every learner | no | last 0.x |
| 4 | `ope.Policy` → `ope.Probabilities` | yes, alias for one version | last 0.x |
| 5 | Write/Read for streams, Save/Load for paths | yes, aliases for one version | last 0.x |
| 6 | `dqn.TargetTau` → `Tau`; `offline` `Steps` → `TotalSteps` | yes | last 0.x |
| 7 | `dqn.Targets`, `dqn.HuberGradient` to `internal` | yes | last 0.x |
| 8 | adapter of `recurrent.Policy` for `eval.Run` | no | any time |
| 9 | `ErrConfig`, `export:` messages, receiver names; a context for `ope.FQE` | no (yes for `FQE`) | any time; `FQE` in the last 0.x |

The tool `apidiff` (golang.org/x/exp/cmd/apidiff) between the last 0.x tag and 1.0 should show exactly the changes of this table and nothing else.
