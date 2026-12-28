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
policy := res.Policy()
```

The policy lag of a fragment is the number of learner updates between its
snapshot and the update that uses it; `Result.MeanLag` and `Result.MaxLag`
report it, with the throughput in `Result.StepsPerSecond`. Discrete and box
action spaces (below), one machine; multi-discrete spaces are refused.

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

**Why, and version 2.** Version 1 tested the wrong thing. V-trace, the
advantages and the entropy gradient match the paper; there is no error in what
is computed. On plain cart-pole a step costs about a microsecond, and the
single learner is the bottleneck: on the development seeds the throughput was
about 46,000 steps a second with one actor and 40,000 to 44,000 with two, four
or eight. More actors help when the environment is slow, which is what the
package is for: with a step of 200 µs it ran 2,800, 5,400, 11,000 and 23,800
steps a second with one, two, four and eight actors. The return threshold, 475,
also asked more than the A2C gate asks of A2C (200); on the development seeds
four actors and one each reached 500 on nine of ten. Version 2, declared
before its run on the seeds 111 to 120, asks for throughput where it matters
and for no loss of quality: with steps of 200 µs four actors run at least
3 times the steps a second of one, and on plain cart-pole the IQM of four
actors' greedy return is at least 0.9 times that of one. It is **met**: a
ratio of 4.05 on every seed (16,250 against 4,015 steps a second), and an IQM
of 500 against 500.

Use `async` when a step of the environment is expensive, a simulator or a
service call. On cheap environments it is not faster than `pg`.

## Box actions (v0.40)

For a box action space the policy network outputs a mean and a log standard
deviation per dimension (the log standard deviation is clamped to [−5, 2]),
as in package `pg`. An actor samples a Gaussian action, sends the environment
the action clipped to the box, and stores the unclipped action and its log
density under its snapshot. The learner's ratio is
`exp(log π(a|x) − log μ(a|x))`, clipped as for discrete actions; the entropy
bonus is that of the Gaussian. `Result.Policy()` returns the mean, clipped to
the box.

The gradient of the log density is checked against a numerical one. The test
`TestContinuousActorLearnsToTrack` trains four actors on a one-dimensional task
whose reward is minus the squared distance of the action to a target in the
observation: after 60,000 steps the greedy return was −0.08 per episode, where
answering 0 gives −6.7. On the pendulum (rewards scaled by 0.1, 300,000 steps,
development seeds 1 to 3) it stayed at the level of a random policy (−1,598,
−1,610, −1,561), as A2C does in package `pg`: one on-policy step per batch is
not enough for the swing-up at that budget. There is no gate for box actions.
