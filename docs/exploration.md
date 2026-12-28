# Exploration: state-dependent noise and random network distillation

Two ways to explore beyond the noise of a policy's own distribution.

| Method | Where | For |
| --- | --- | --- |
| State-dependent exploration (gSDE) | `pg.Config.GSDE` | PPO and A2C on a `space.Box` action |
| Random network distillation (RND) | package `rnd` | any learner, any `space.Box` observation |

## State-dependent exploration (gSDE)

With `GSDE` the actor gives only the mean of each action dimension. The noise
is `εᵀz(s)`: `z(s)` are the features of the actor's last hidden layer (they
are not trained through the noise) and `ε` is a matrix with an entry
`N(0, σ_ij²)` for every feature `i` and action dimension `j`. The matrix is
drawn at the start of every rollout and then every `SDEEvery` steps (default
8; −1 draws it once per rollout). Within a draw the same state gives the same
action, so the exploration is smooth in time instead of a new random number
at every step. The log standard deviations `log σ_ij` are parameters of their
own with Adam, start at `SDELogStd` (default −2) and are returned in
`Result.SDELogStd`; checkpoints store them in the field `sde`.

```go
res, err := pg.Train(ctx, scaled, pg.Config{Method: pg.PPO, TotalSteps: 1_000_000, Rollout: 2048, GSDE: true})
```

The gradients of the log-probability and of the entropy with respect to the
mean and to every `log σ_ij` are checked against finite differences in
`pg/sde_test.go`. TRPO is not supported: its trust region covers the network's
outputs, not the noise parameters.

**Measured (v0.37).** On the pendulum with the reward scaled by 0.1 and a
million steps, PPO with gSDE reached an IQM of −173 over ten confirmation
seeds (nine of ten at −200 or better, one at −678); the default Gaussian
policy reached −159 on the same seeds. gSDE meets the gate's threshold of
−200 but is not better than the default here: the probability that a gSDE run
returns more is 0.12 [0.00, 0.32]. With one draw per rollout it stayed near
the random level on the development seeds (about −850), which is why the
default draws every 8 steps.

## Random network distillation (RND)

`rnd.New(dim, cfg)` makes a bonus for novelty: a fixed, randomly initialized
target network and a predictor that learns to reproduce its output on the
observations the agent sees. The bonus of an observation is the squared
prediction error, large on what is new and small on what was seen often,
divided by the running standard deviation of the bonuses. Observations are
normalized with running statistics and clipped to `[−Clip, Clip]` before they
enter the networks. `rnd.Wrap(e, b)` returns an environment whose reward is the
inner reward plus `Coef` times the bonus of the next observation, and trains
the predictor every `UpdateEvery` steps on the observations since the last
update.

The bonus is positive at every step. When reaching the goal ends the episode,
an agent that goes there loses the bonuses it would still collect, and a
constant `Coef` can teach it to wander instead. `Config.DecaySteps` lets
`Coef` fall linearly to zero over that many observations, so that the learner
ends on the task's own reward; about half of the training steps works on the
sparse grid.

```go
b, _ := rnd.New(2, rnd.Config{DecaySteps: 100_000, Seed: 1})
w, _ := rnd.Wrap(grid, b)                      // train any learner on w
res, _ := pg.Train(ctx, w, pg.Config{Method: pg.PPO, TotalSteps: 200_000, Seed: 1})
// evaluate res on grid, the environment without the bonus
```

`Env.Extrinsic` and `Env.Intrinsic` hold the two parts of the episode's
return. The published method keeps the intrinsic return apart, with a second
value head, and treats it as non-episodic; here the bonus is added to the
reward, which keeps every learner unchanged.

**Measured (v0.36).** On the 20×20 sparse grid (`envs.NewSparseGrid(20, 200)`,
a random walk finds the goal in about 0.4 % of the episodes), PPO with the
bonus had a greedy policy that reached the goal on eight of ten confirmation
seeds after 200,000 steps, PPO without it on four. The first clause of the
gate (70 % with the bonus) is met; the second, that the bonus is shown to
help, is not: the probability that a run with the bonus does better is 0.70
with a 95 % interval of [0.50, 0.90], whose lower end is not above 0.5. Ten
seeds are too few to separate eight from four at this level. See
[gates](gates.md).

**Why, and version 2.** On the development seeds 21 to 40 every run with the
constant bonus found the goal during training (without it 9 of 20 did), but
only 12 greedy policies went there afterwards: the bonus made ending the
episode costly. With `DecaySteps` 100,000 (half the budget) 16 of 20 did;
centring the bonus at zero instead gave 13. Version 2 of the gate, declared
before its run on the seeds 111 to 120, uses `DecaySteps` 100,000 and replaces
the second clause with what the bonus is for, finding the goal: the step at
which a run first reaches it during training (200,001 when never). It is
**met, at the margin**: 7 of 10 greedy policies reach the goal (without the
bonus 5), and the probability that the bonus finds it sooner is 0.80
[0.52, 1.00]; with the bonus every run found it, between 1,800 and 28,700
steps, without it six of ten.

More budget does not help (v0.41, development seeds 41 to 56, 16 runs each): at 200,000 steps and `DecaySteps` 100,000 every greedy policy reached the goal (16 of 16); at 400,000 steps 12 of 16 did with `DecaySteps` 100,000 and 9 of 16 with 200,000. The margin of version 2 is a matter of its seeds, not of its budget, so the gate stays as it is.

**The intrinsic head (v0.39, experimental).** The published form is
available too: `rnd.WrapIntrinsic(e, b)` leaves the reward unchanged and
reports the bonus of every step through `env.IntrinsicReporter`, and
`pg.Config.Intrinsic` gives PPO, A2C and TRPO a second critic for it with its
own discount (default 0.99) and GAE; the advantage is the task's plus `Coef`
(default 0.5) times the intrinsic one. The intrinsic return is not episodic
unless `Episodic` is set: an episode's end does not cut it. On the
development seeds 41 to 50 (PPO, 200,000 steps, the sparse grid), the greedy
policy reached the goal on 10 of 10 seeds with the added, decaying bonus of
version 2, on 4 without a bonus, and with the head on 6 (`Coef` 0.5), 5
(`Coef` 1), 8 (`Coef` 1 and `DecaySteps` 100,000) and 9 (the same, episodic).
Every variant with a bonus found the goal during training on every seed. The
head is therefore not better than the added bonus here, and no gate claims
it; the added bonus with `DecaySteps` stays the recommended use. With
`Intrinsic` a run takes no checkpoints.
