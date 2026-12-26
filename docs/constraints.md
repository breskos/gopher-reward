# Constrained reinforcement learning

A reward alone does not say what a policy may do on the way. A constraint keeps the mean cost per episode at or below a limit while the policy maximizes the reward. A penalty in the reward trades the two off with a fixed weight; the constraint learns that weight as a Lagrange multiplier.

Package: `github.com/breskos/gopher-reward/pg` (PPO), with the cost wrapper in `env`.

## Use

The environment reports a cost per step with `env.WithCost`. The cost is a function of the observation the step reached:

```go
tl, err := env.TimeLimit(pendulum, 200)
if err != nil {
	return err
}
e, err := env.WithCost(tl, func(obs []float64) float64 {
	if math.Abs(obs[2]) > 4 { // angular speed above 4 rad/s
		return 1
	}
	return 0
})
if err != nil {
	return err
}
res, err := pg.Train(ctx, e, pg.Config{
	Method:     pg.PPO,
	TotalSteps: 200_000,
	Seed:       1,
	Constraint: &pg.Constraint{Limit: 40}, // mean cost per episode
}, nil)
```

`Iteration.Cost` reports the mean cost of the episodes that finished in each rollout, and `Iteration.Lambda` the multiplier. `Result.Lambda` holds the multiplier at the end.

## How it works

- A second critic predicts the discounted cost. Its advantages are computed like the reward's, with the same γ and λ.
- The policy is trained on `(A_reward − λ·A_cost) / (1 + λ)`, normalized as usual.
- After each rollout, `λ` moves by `LearningRate · (mean episode cost − Limit)` and stays at zero or more. `LearningRate` defaults to 0.01.
- The multiplier and the cost critic are part of a checkpoint (see [checkpoints](checkpoints.md)); a resumed constrained run continues exactly.

## Errors

- `Constraint` needs `Method: pg.PPO`. A2C and TRPO do not support it yet.
- The environment must report a cost (`env.CostReporter`); otherwise `Train` returns an error that names `env.WithCost`.
- A checkpoint with a constraint resumes only with a constraint, and the other way round.

## Gate

Pendulum with 200-step episodes, a cost of 1 above 4 rad/s, a limit of 40 per episode, PPO for 200,000 steps, seeds 1 to 3 (`TestConstraintGate`, skipped under `-short`). Measured over the last 20 % of training, against the same seed without a constraint:

| Seed | Mean cost (limit 40) | Return, unconstrained | Return, constrained | Difference |
| --- | --- | --- | --- | --- |
| 1 | 17.1 | −1119.4 | −1485.3 | −32.7 % |
| 2 | 27.2 | −1145.5 | −1386.2 | −21.0 % |
| 3 | 12.3 | −1181.1 | −1384.4 | −17.2 % |

- **Cost clause, met:** the mean cost is at or below the limit on all three seeds, with a wide margin.
- **Return clause, not met:** the return is more than 20 % below the unconstrained run on seeds 1 and 2 (and within 20 % on seed 3). The constraint is more conservative than needed: the cost falls well below the limit, and the multiplier swings. Lowering the learning rate or the limit did not fix this in the exploration on seeds 1 and 2 (the two runs with learning rate 0.05 were not better overall); the gate was not changed to fit the result.

The threshold of 4 rad/s was chosen after looking at the speeds of the unconstrained policy on seeds 1 and 2: it is exceeded on 41 to 50 % of the steps there. Seed 3 was not looked at before the gate ran.

## Lagrangian SAC

`sac.Config.Constraint` adds a cost critic next to the reward critics. After each episode the multiplier moves by `LearningRate · (mean episode cost − Limit)` and stays at zero or more (default learning rate 0.01). The actor follows the reward critic less λ times the gradient of the cost critic. The checkpoint holds the cost critic, its target and optimizer, λ and the episode costs, so a resumed run continues exactly. Quantile critics and CrossQ are refused with a constraint. The environment must report costs (`env.CostReporter`).

Gate (`TestConstraintGate` in `sac`, declared before the run): the same pendulum and limit 40, 60,000 steps, hidden layers 64 and 64, seeds 1 to 3, measured over the last 20 % of training against the same seed without a constraint.

| Seed | Mean cost (limit 40) | Return, unconstrained | Return, constrained | Difference | Multiplier λ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8.8 | −121.7 | −123.9 | −1.8 % | 0.000 |
| 2 | 10.0 | −141.1 | −145.6 | −3.2 % | 0.000 |
| 3 | 10.7 | −150.7 | −148.9 | +1.2 % | 0.000 |

Both clauses hold, but the gate does not test the multiplier. The limit never binds: λ stays at zero on every seed and the mean cost is a quarter of the limit, so the constrained run is the unconstrained run. The result shows that the constrained code path does not break learning; it does not show that the dual step keeps a cost below a limit that the policy would exceed. The gate was not changed to fit this. A gate with a limit that binds for SAC is still open.

## Not included

- A binding-limit gate for Lagrangian SAC (see above).
- Second-order projections and shields.
- A cost that depends on the action; the wrapper gets the observation the step reached.
