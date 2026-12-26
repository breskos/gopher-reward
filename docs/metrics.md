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
- Labels are not supported. A metric has one series; the name carries the distinction.

## Gate

The output parses with the parser in the tests, every family has its help and type, the histogram buckets are cumulative, and the write error of the writer is returned at every cut of the output (`TestWriteErrorsAreReturned`). The exported agent and training counters are not wired yet; see the roadmap, v0.34.

## Not included

- Labels, summaries and the protobuf exposition.
- The agent and the training loops do not export their counters yet.
