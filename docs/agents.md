# Agents in production

`agent` runs a bandit policy inside a service. It serves decisions identified by an event ID, learns from the reward that arrives later under that ID, detects when the rewards change, and replaces the serving policy only when a retrained candidate is better on held-out data.

![An agent in a service](img/agent-loop.svg)

## Example

```go
a, err := agent.New(agent.Config{Actions: 2, Dim: 3, Epsilon: 0.1, Seed: 1})
if err != nil {
	log.Fatal(err)
}
go a.Run(ctx, time.Hour, func(s agent.Swap, err error) {
	if err == nil && s.Swapped {
		log.Printf("version %d live: %.3f (candidate low bound)", s.Version, s.Candidate.Low)
	}
})

// In the request handler:
d, _ := a.Act(features)
serve(d.Action)

// Later, when the reward is known:
_ = a.Reward(d.ID, 1)
```

## What it does

- **Decisions by event ID.** `Act` returns the action, its probability and an ID. The reward is attached with `Reward(id, reward)` even when it arrives much later. Each ID can be rewarded once; an unknown or repeated ID returns `ErrUnknownEvent`.
- **Online learning.** The live policy learns from each reward as it arrives. Every event is also logged for retraining (the newest `LogSize`).
- **Drift detection.** ADWIN from gopher-learn watches the rewards (`DriftDelta`, default 0.002). After a detected change, `Drifted()` reports it and the next retraining uses only the events since the change, so the policy is not fitted on rewards from the old regime.
- **Background retraining.** `Retrain` fits a candidate on a snapshot of the log without holding the lock; decisions keep being served. Only the evaluation and the swap run under the lock. `Run` calls `Retrain` periodically.
- **Guardrail.** The last `Holdout` share of the events (default 30 %) is held out. Both the live policy and the candidate are judged there with SNIPS. The candidate goes live only if its lower 95 % bound is above the live policy's point estimate. The result is returned as a `Swap`, so the application can log or alert on it.
- **Outcomes.** `Outcome(id, map[string]float64)` passes what the application observed to `Config.Reward` (a `reward.Reward` from v0.1), and the result is the reward of the decision. Without `Config.Reward` it returns `ErrNoReward`.
- **Expiry.** With `Expiry` set, a decision still unrewarded after that time is logged with `DefaultReward`, so silence counts as a result. Expiry runs on each `Act` and `Reward`; it scans the pending decisions, so its cost grows with them.
- **Versions and rollback.** Each swap creates a version; the last `Versions` are kept (default 5). `Rollback(n)` makes version `n` live again. Its learner is fitted again from the events it was fitted on, because the bandit learners cannot be copied, so online updates made after the swap are not carried over.

## Limits

- **Save and load.** `Agent.Write(w)` writes the live policy, the logged events, the versions, the decisions waiting for a reward, the drift detector and the counts of `Stats` (since v0.39); `agent.Read(r, cfg)` restores them. The configuration is not stored: pass the same `Actions` and `Dim`. The bandit learners have their own `bandit.Write` and `bandit.Read`, which keep the random source, so a loaded learner makes the same choices.
- **Exploration floor.** `MinProbability` (at most `1/Actions`) gives every action at least that probability when a decision is served. The served probabilities are `(1−Actions·m)·p + m` for the learner's probabilities `p`, so exploration never stops and every action keeps support for off-policy evaluation. The agent draws the action itself, with its own saved random source, and logs the probability it served. The guardrail judges the floored policy, the one that is actually served.

The floor is a bound on exploration cost: with `m = 0.05` and two actions, the worse action is served at least 5 % of the time. The learners' own `Act` is no longer used by the agent.

With the floor set, the roadmap's v0.5 items are all implemented.
- The guardrail judges the candidate on a fixed share of the newest events. With few events, the lower bound is wide and the candidate rarely passes; that is the intended conservatism.
- Retraining is a batch fit on the logged events, not fine-tuning of the live policy.

See [the roadmap](../ROADMAP.md#v050--agents-in-production) and [the changelog](../CHANGELOG.md).
