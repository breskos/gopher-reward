# Asynchronous actors and learner (V-trace)

`async.Train` (v0.30) runs `Actors` goroutines, each with its own environment
from `newEnv`, and one learner. An actor plays fragments of `Unroll` steps with
the latest snapshot of the policy it has taken and sends them with the
probability of every action under that snapshot. The learner takes `Batch`
fragments, computes V-trace targets with the current value network and the
ratio of the current policy to the snapshot's, clipped at `RhoBar` and `CBar`,
makes one step on the policy (advantage `ρ_t·(r_t + γ·v_{t+1} − V(x_t))` and an
entropy bonus) and on the value network, and publishes a new snapshot.

```go
res, err := async.Train(ctx, func() (env.Env, error) { return envs.NewCartPole(nil) },
    async.Config{TotalSteps: 450_000, Actors: 4, Seed: 1})
fmt.Println(res.MeanLag, res.MaxLag, res.StepsPerSecond)
policy := async.Greedy(res.Actor)
```

The policy lag of a fragment is the number of learner updates between its
snapshot and the update that uses it; `Result.MeanLag` and `Result.MaxLag`
report it, with the throughput in `Result.StepsPerSecond`. Discrete actions
only, one machine.

**Not reproducible.** The actors and the learner race, so a run varies a little
from run to run, with any number of actors. Use package `pg` for runs that
repeat bit for bit.

**Measured (v0.30).** With four actors and 450,000 steps (1.5 times the A2C
gate's budget) on cart-pole, the greedy return had an IQM of 467 over ten
confirmation seeds, six of ten at 475 or more: the gate is **not met**. With
one actor every seed reached 500. With four actors the largest lag was 44
updates against 3 with one, and the runs with lag learned less reliably; the
throughput was about the same (median 9,400 against 10,300 steps a second,
while ten runs shared the machine), because the learner, not the actors, is
the bottleneck on cart-pole. See [gates](gates.md).
