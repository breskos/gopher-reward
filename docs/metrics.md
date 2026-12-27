# Metrics

A service that runs an agent or a training loop wants the numbers in the monitoring it already has. Package `metrics` gives counters, gauges and histograms without dependencies, a registry that names them, and an HTTP handler that writes them in the text exposition format.

Package: `github.com/breskos/gopher-reward/metrics`.

## Use

```go
reg := metrics.NewRegistry()
decisions, err := reg.NewCounter("gopher_reward_decisions_total", "Decisions taken.")
floor, err := reg.NewGauge("gopher_reward_exploration_floor", "Current exploration floor.")
rewards, err := reg.NewHistogram("gopher_reward_reward", "Rewards received.", []float64{0, 0.5, 1})

decisions.Inc()
floor.Set(0.05)
rewards.Observe(1)

http.Handle("/metrics", reg.Handler())
```

Every constructor returns an error for a name that is not valid, a name already registered, and histogram bounds that are not finite and strictly increasing (`metrics.ErrBuckets`).

## Values another type keeps

`NewCounterFunc` and `NewGaugeFunc` register a counter or a gauge whose value is read from a function each time the registry is written. Use them when the number already lives somewhere else, so that it is not counted twice:

```go
err := reg.NewGaugeFunc("app_queue_length", "Jobs waiting.", func() float64 { return float64(q.Len()) })
```

The function must be safe for concurrent use; for a counter it must not go down. A nil function is refused.

## Labels

`NewCounterVec` and `NewGaugeVec` (v0.39) register a counter or a gauge with label names; `With` returns the instrument of one combination of label values, created on first use. Keep the instrument when it is used on a hot path, so that the lookup is not repeated:

```go
served, err := reg.NewCounterVec("app_served_total", "Requests served.", "route", "code")
ok, err := served.With("/offer", "200")
ok.Inc()
```

Each combination is written as one series, `app_served_total{route="/offer",code="200"} 1`, sorted by the label values; a backslash, a quote and a newline in a value are escaped. Label names follow the rules of metric names without colons and may not start with two underscores; a name given twice and a `With` with the wrong number of values are refused.

## Training loops

Every learner reports its progress through the `Progress` callback of its configuration. `metrics.NewTraining(reg, prefix)` (v0.39) registers the gauges `<prefix>_updates`, `<prefix>_steps` and `<prefix>_mean_return`, and `Report` sets them from the callback:

```go
tm, err := metrics.NewTraining(reg, "shop_ppo")
cfg.Progress = func(it pg.Iteration) { tm.Report(it.Index, it.Steps, it.MeanReturn) }
```

A NaN mean return, as in a report without a finished episode, keeps the last one.

## The agent

`agent.RegisterMetrics(reg, a, prefix)` registers the counts and the state of an agent, read from `Agent.Stats` at each write (`gopher_reward_agent` when the prefix is empty):

| Name | Type | Meaning |
| --- | --- | --- |
| `<prefix>_decisions_total` | counter | actions chosen by `Act` |
| `<prefix>_rewards_total` | counter | rewards recorded by `Reward` and `Outcome` |
| `<prefix>_expired_total` | counter | decisions rewarded with `DefaultReward` after `Expiry` |
| `<prefix>_drifts_total` | counter | changes the drift detector found in the rewards |
| `<prefix>_swaps_accepted_total` | counter | retrainings whose candidate replaced the live policy |
| `<prefix>_swaps_rejected_total` | counter | retrainings whose candidate was kept out |
| `<prefix>_rollbacks_total` | counter | successful rollbacks |
| `<prefix>_pending_decisions` | gauge | decisions waiting for their reward |
| `<prefix>_policy_version` | gauge | number of the live policy |
| `<prefix>_exploration_floor` | gauge | `Config.MinProbability` |

```go
a, _ := agent.New(agent.Config{Actions: 3, Dim: 4})
reg := metrics.NewRegistry()
if err := agent.RegisterMetrics(reg, a, "shop_offers"); err != nil {
	log.Fatal(err)
}
http.Handle("/metrics", reg.Handler())
```

The counts start at zero when the agent is created. Since v0.39 `Agent.Write` saves them and `agent.Read` restores them, so the counters of a service that reloads its agent go on; an agent read from a state written before v0.39 starts at zero. A second registration under the same prefix is refused; two agents in one registry need two prefixes. `ExampleRegisterMetrics` in package `agent` shows the whole output. The counters add no allocation to `Act` and `Reward` (8.9 objects per decision before and after, `TestActAllocationBudget`).

## What it writes

Families are sorted by name. Each has a `# HELP` and a `# TYPE` line, then its samples:

```
# HELP gopher_reward_decisions_total Decisions taken.
# TYPE gopher_reward_decisions_total counter
gopher_reward_decisions_total 1
# HELP gopher_reward_reward Rewards received.
# TYPE gopher_reward_reward histogram
gopher_reward_reward_bucket{le="0"} 0
gopher_reward_reward_bucket{le="0.5"} 0
gopher_reward_reward_bucket{le="1"} 1
gopher_reward_reward_bucket{le="+Inf"} 1
gopher_reward_reward_sum 1
gopher_reward_reward_count 1
```

A histogram's buckets are cumulative, and the `+Inf` bucket equals the count. The tests parse the output with a parser written next to them and check these rules.

## Rules

- Counters only go up. `Add` with a negative value is ignored: a decrement is a bug, and a panic would make it worse in a service.
- A NaN observation is ignored by a histogram; a gauge accepts any value, and NaN and infinities are written as `NaN`, `+Inf` and `-Inf`.
- Every instrument is safe for concurrent use. The tests run many goroutines that update and render at once, under the race detector, and check that the totals are exact.
- Counters and gauges can have labels (`NewCounterVec`, `NewGaugeVec`); histograms and the function-backed instruments have one series.

## Gate

The output parses with the parser in the tests, every family has its help and type, the histogram buckets are cumulative, and the write error of the writer is returned at every cut of the output (`TestWriteErrorsAreReturned`). The agent's counters are checked against a run with known decisions, rewards, expiries, a drift, an accepted and a rejected retraining and a rollback (`TestStatsCountWhatTheAgentDid`, `TestStatsCountDrift`).

## Not included

- Labels on histograms and on the function-backed instruments, summaries and the protobuf exposition.
- The training loops do not register metrics themselves; `metrics.Training` takes the numbers from their `Progress` callbacks.
