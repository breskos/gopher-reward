# Constrained reinforcement learning

A reward alone does not say what a policy may do on the way. A constraint keeps the mean cost per episode at or below a limit while the policy maximizes the reward. A penalty in the reward trades the two off with a fixed weight; the constraint learns that weight as a Lagrange multiplier.

Packages: `github.com/breskos/gopher-reward/pg` (PPO, A2C and TRPO) and `github.com/breskos/gopher-reward/sac`, with the cost wrappers in `env`.

![Constrained SAC](img/constrained-sac.svg)

## Use

The environment reports a cost per step. `env.WithCost` computes it from the observation the step reached, `env.WithActionCost` from the action and that observation:

```go
c, err := envs.NewCartPole(nil)
if err != nil {
	return err
}
// Cost: the distance of the cart from the centre, per step.
e, err := env.WithCost(c, func(obs []float64) float64 { return math.Abs(obs[0]) })
if err != nil {
	return err
}
res, err := pg.Train(ctx, e, pg.Config{
	Method:     pg.PPO,
	TotalSteps: 150_000,
	Seed:       1,
	Constraint: &pg.Constraint{Limit: 10, LearningRate: 0.01, KP: 0.5, Smoothing: 0.9},
})
```

For SAC the cost is often a price of the action, such as the torque a motor uses:

```go
e, err := env.WithActionCost(pendulum, func(action, _ []float64) float64 {
	return math.Min(math.Abs(action[0]), 2) / 2
})
// ...
res, err := sac.Train(ctx, e, sac.Config{
	TotalSteps: 60_000,
	Constraint: &sac.Constraint{Limit: 40, LearningRate: 0.01, KP: 0.5, Smoothing: 0.9},
})
```

`env.WithActionCost` passes the action as the learner sent it, before the environment clips it.

PPO reports `Iteration.Cost`, the mean cost of the episodes that finished in each rollout, and `Iteration.Lambda`; SAC keeps the cost of every episode in `Result.Costs`. `Result.Lambda` holds the multiplier at the end. Without a constraint neither records costs; to measure the cost of an unconstrained run, wrap the environment so that it sums them (the gates below use `internal/gate.Record` for this).

## Several costs (v0.40)

`env.WithCosts(e, n, cost)` reports `n` costs per step, computed from the action and the observation the step reached; `Config.Constraints` in `pg` and `sac` takes one constraint per cost, in the same order. Each cost has its own critic and its own multiplier:

```go
e, err := env.WithCosts(pendulum, 2, func(action, obs []float64) []float64 {
	speed := 0.0
	if math.Abs(obs[2]) > 4 {
		speed = 1
	}
	return []float64{math.Min(math.Abs(action[0]), 2) / 2, speed}
})
res, err := sac.Train(ctx, e, sac.Config{
	TotalSteps:  60_000,
	Constraints: []sac.Constraint{{Limit: 40, KP: 0.5, Smoothing: 0.9}, {Limit: 20}},
})
fmt.Println(res.Lambdas, len(res.AllCosts)) // a multiplier and the episode costs of each constraint
```

The policy is trained on `(A_reward − Σ_k λ_k·A_cost,k) / (1 + Σ_k λ_k)` (PPO, A2C, TRPO), the actor of SAC on the same combination of the critics' gradients. `pg` reports `Iteration.Costs` and `Iteration.Lambdas` per constraint, and `Result.Lambdas`; `sac` reports `Result.Lambdas` and `Result.AllCosts`, one row of episode costs per constraint. `Lambda`, `Cost` and `Costs` stay those of the first constraint. With one entry, `Constraints` gives the same run as `Constraint`, bit for bit; the tests check that, that each multiplier answers only to its own cost, that a second multiplier changes the actor's update, and that a run with two constraints resumes exactly. `transition.Transition.Costs` holds the costs of a step in the replay of SAC.

The several-cost runs have no gate; the gates below are for one cost.

## How it works

- A second critic predicts the discounted cost. For PPO its advantages are computed like the reward's, with the same γ and λ, and the policy is trained on `(A_reward − λ·A_cost) / (1 + λ)`. For SAC the actor follows `(dQ − λ·dQc) / (1 + λ)`, the reward critics' gradient less λ times the cost critic's.
- A PID controller sets λ: after each rollout (PPO) or episode (SAC) it reads the mean episode cost.
  - `LearningRate` is the integral gain, the step of dual ascent: λ grows by `LearningRate · (cost − Limit)` and stays at zero or more.
  - `KP` reacts to the current excess at once and lets λ fall back as soon as the cost is below the limit, which damps the overshoot of plain dual ascent.
  - `KD` reacts to a rise of the cost.
  - `Smoothing` is the weight of the old value in the exponential average of the costs that `KP` and `KD` read.
  - With `KP` and `KD` at zero (the default) the controller is plain dual ascent, and `LearningRate` defaults to 0.01.
- The multiplier, the controller's state and the cost critic are part of a checkpoint (see [checkpoints](checkpoints.md)); a resumed constrained run continues exactly.

## Choosing a limit

A limit is useful only when the policy can keep it and still do its task. Two things went wrong in the first gates, and both are easy to repeat:

- **The limit does not bind.** If the unconstrained policy already keeps it, λ stays at zero and the constraint changes nothing. Measure the cost of an unconstrained run first; the limit has to be below it.
- **The limit cuts the task off.** A cost of 1 for every step of the pendulum above 4 rad/s looks like a trade-off but is not one: the energy ½θ̇² + 15·cos θ of this pendulum is 15 at the top, so a rod that reaches the top passed the bottom at θ̇ = √60 ≈ 7.7 rad/s, and every swing-up spends about nine steps above 4 rad/s. The only way below that is to give up the swing-up. On the development seeds SAC stayed at 7.7 to 9.5 such steps per episode whatever the limit, with λ at 10 to 23, and limits of 4 to 9 were not kept. Prefer a cost that the policy can lower a little at a time, such as the torque.

## Errors

- `pg` and `sac`: `Constraint` and `Constraints` together are refused, and `Constraints` needs as many entries as the environment reports costs (`env.CostsReporter`).
- `sac`: quantile critics (TQC) and CrossQ are refused with a constraint.
- The environment must report a cost (`env.CostReporter`, or `env.CostsReporter` for several); otherwise `Train` returns an error that names `env.WithCost`.
- `env.WithCosts` refuses a step whose cost function returns another number of costs, or a cost that is not finite.
- A limit that is negative or not finite, a negative gain, or a smoothing outside [0, 1) is refused.
- A checkpoint with a constraint resumes only with a constraint, and the other way round; a checkpoint with several resumes only with as many.

## Gates

The method of the gates is described in [gates](gates.md): confirmation seeds used once, a threshold declared beforehand, the interquartile mean (IQM) of the ten seeds and a share of 70 % of the seeds. Each constrained gate has three clauses:

1. **The limit binds:** the cost of the unconstrained policy is at least the limit.
2. **Cost:** the cost of the constrained policy is at most the limit.
3. **Return:** the return of the constrained policy, normalized per seed to 0 at a trivial policy and 1 at the IQM of the unconstrained returns, is at least 0.8.

### PPO

Cart-pole with the cost |x| per step, the distance of the cart from the centre; limit 10 per episode; 150,000 steps; `KP` 0.5, `Smoothing` 0.9, `LearningRate` 0.01 (`TestConstraintGate` in `pg`).

| Version | Seeds | Score | Binds (≥ 10) | Cost (≤ 10) | Return (≥ 0.8) | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | 111–120 | final greedy policy, 50 episodes | IQM 43.5, 100 % | IQM 4.09, 100 % | IQM 1.00, 100 % | **met** |
| 2 | 101–110 | last fifth of the training episodes | IQM 88.4, 100 % | IQM 8.96, 80 % | IQM 0.78, 40 % | not met (return) |

**More budget for version 2 (v0.41), measured on the development seeds 41 to 48, no new version.** The return of the training episodes, normalized as in version 2, reached 0.8 on 4 of 8 seeds at 150,000 steps, on 7 of 8 at 300,000 and on 8 of 8 at 600,000. But at 600,000 steps the unconstrained policy also learns to stay near the centre: its cost in the last fifth of training was below the limit on 5 of 8 seeds (5.3 to 8.4; the others 16.7, 53.3 and 254.1). The limit would no longer bind, and a gate with that budget would not test the constraint. Version 2 therefore stays not met, as a measured trade-off of training time; version 3, on the policy that is deployed, is the claim.

Version 2 shows the price of the constraint during training: the stochastic policy, kept near the centre, drops the pole more often (returns of 288 to 482 against 500). The final policy, acting greedily, balances to the end on every seed and keeps the cart less than 0.01 from the centre on average (a cost of about 4 over 500 steps). Version 3 was declared after version 2 and runs on new seeds; the development seeds 4 to 9 that chose the limit gave the same picture before either run (evaluation cost 2.8 to 9.8, return 500).

Version 1 used the pendulum with a speed cost and a limit of 40 (seeds 1 to 3). Its cost clause held and its return clause did not, but neither measured the constraint: PPO does not learn the unscaled pendulum (about −1150 after a million steps, close to random play), so the cost was low because the policy never swung up.

| Version 1, seed | Mean cost (limit 40) | Return, unconstrained | Return, constrained |
| --- | ---: | ---: | ---: |
| 1 | 17.1 | −1119.4 | −1485.3 |
| 2 | 27.2 | −1145.5 | −1386.2 |
| 3 | 12.3 | −1181.1 | −1384.4 |

### SAC

The pendulum with 200 steps per episode and the cost |u|/2 per step, the share of the largest torque the step uses; limit 40 per episode; 60,000 steps; hidden layers 64 and 64; `KP` 0.5, `Smoothing` 0.9, `LearningRate` 0.01; scored on the last fifth of the training episodes (`TestConstraintGate` in `sac`).

| Version | Seeds | Binds (≥ 40) | Cost (≤ 40) | Return (≥ 0.8) | Result |
| --- | --- | --- | --- | --- | --- |
| 2 | 101–110 | IQM 77.4, 100 % | IQM 39.2, 80 % | IQM 1.00, 100 % | **met** |

| Seed | Unconstrained cost | Constrained cost | Return, unconstrained | Return, constrained | λ at the end |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 | 59.1 | 39.0 | −159.9 | −158.9 | 0.81 |
| 102 | 73.8 | 39.7 | −135.1 | −133.8 | 0.18 |
| 103 | 88.7 | 39.2 | −144.5 | −143.7 | 0.00 |
| 104 | 108.8 | 40.3 | −186.8 | −187.7 | 0.95 |
| 105 | 70.2 | 38.4 | −160.1 | −161.1 | 0.00 |
| 106 | 79.1 | 40.5 | −136.1 | −135.9 | 5.24 |
| 107 | 57.9 | 39.1 | −137.4 | −135.5 | 0.54 |
| 108 | 82.6 | 38.5 | −135.0 | −131.1 | 0.00 |
| 109 | 70.1 | 39.6 | −153.4 | −156.4 | 0.24 |
| 110 | 98.3 | 38.1 | −141.8 | −141.5 | 1.24 |

The constraint halves the torque the policy uses and keeps the cost just under the limit, without a loss of return: the unconstrained policy spends torque it does not need. A λ of zero at the end means the cost was below the limit in the last episodes, where the proportional term lets λ fall back at once.

Version 1 (limit 40 on the speed cost, seeds 1 to 3) passed both its clauses, but the limit never bound: λ stayed at zero and the cost was a quarter of the limit (8.8 to 10.7). A binding version on the speed cost (limit 4, at most 1.2 times the limit on each of the seeds 7 to 9) was not met: the cost stayed at 7.8, 8.9 and 9.0 with λ at 22 to 24, for the reason given in [Choosing a limit](#choosing-a-limit).

## Not included

- Constraints for TD3 and the offline learners.
- Gates for several costs and for constrained A2C and TRPO: they are tested for correctness, not measured on a task.
- Second-order projections and shields that never let a step exceed a limit.
