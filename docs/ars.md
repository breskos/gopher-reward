# Augmented random search (ARS)

Package `ars` implements augmented random search (Mania, Guy and Recht, 2018). It is a gradient-free method for small deterministic policies. Each iteration draws `Directions` random directions. Every direction is tried in a plus and a minus perturbation of the parameters, and each perturbed policy runs `Rollouts` episodes. The parameters move along the `Top` best directions, scaled by the spread of their returns.

```go
res, err := ars.Train(ctx, pool, ars.Config{
	Iterations: 4000, Hidden: []int{8}, StepSize: 0.05, Noise: 0.2,
	Rollouts: 8, MinSpread: 30, Seed: 1,
})
if err != nil {
    return err
}
sum, err := eval.Run(ctx, env, res.Policy(), eval.Config{Episodes: 20, Seed: 100})
```

The `pool` is a slice of environments, one per worker. The candidates of an iteration run in parallel, one goroutine per environment, and every environment is used by one goroutine at a time. The random numbers of an iteration do not depend on the worker that runs a candidate, so a run gives the same result with one environment or with four.

Observations are normalized with running statistics. They are merged once per iteration in a fixed order, after the candidates of that iteration have run, so the normalization does not change while the candidates run.

The policy is a network with tanh hidden layers and a linear output (`Config.Hidden`; nil makes a linear policy). A linear policy starts at zero, as in the paper; hidden layers start from random weights. With a discrete action space the policy takes the largest output; with a Box it clips the output to the bounds.

| Setting | Default | Pendulum setting |
| --- | --- | --- |
| `Directions` | 16 | 16 |
| `Top` | `Directions/2` | 8 |
| `StepSize` | 0.02 | 0.05 |
| `Noise` | 0.03 | 0.2 |
| `Hidden` | nil (linear) | {8} |
| `Iterations` | 100 | 12,000 |
| `Rollouts` | 1 | 8 |
| `MinSpread` | 0 | 30 |
| `MaxEpisodeSteps` | 1000 | 1000 (the pendulum truncates at 200) |

The defaults are the paper's values for a linear policy. The pendulum needs the settings in the last column, and the reasons are below.

## Results

| Task | Setup | Seeds | Mean return, 20 evaluation episodes |
| --- | --- | --- | --- |
| Cart-pole | linear policy, 300 iterations, defaults | 1, 2, 3 | 500, 500, 500 |
| Pendulum | the pendulum setting above | 61, 62, 63, 64, 65 | −140.2, −130.7, −180.4, −124.4, −156.6 |

The cart-pole gate (at least 475 on seeds 1 to 3) is met. The pendulum gate (at least −200 on every seed) is met on the seeds 61 to 65, which no run used before the configuration was fixed.

**Version 2 of the cart-pole gate, not met.** Under method 2 ([gates](gates.md)), on the confirmation seeds 101 to 110 with the same setting, seven seeds reach 500 and three (107, 108, 110) stay at 9 to 10, a policy that drops the pole at once: IQM 418 [173, 500] against 475, exactly 70 % of the seeds. The share is met, the IQM is not. With 300 iterations a run either finds the balancing direction or stays where it started; the three seeds stay. The gate was not changed. The pendulum gate, version 2, is met: IQM −153 [−153, −153], every seed between −155 and −152.

**Why, and version 3, met.** The three seeds were not unlucky, they were stuck through a bug. A linear policy started from random weights, as the hidden layers do. On those seeds one action was preferred by far more than a perturbation of ±0.03 changes, so every candidate of an iteration played the same, all returns were equal and the update was zero, at every iteration. The paper starts a linear policy at zero, where every perturbation decides the action. `ars` now does the same (`TestLinearPolicyStartsAtZero` fails without it). On the development seeds 21 to 40 the solved seeds went from 10 to 20. Version 3 of the cart-pole gate, the same setting and threshold on the seeds 111 to 120, is **met**: every seed reaches 500.

The pendulum run is expensive: 12,000 iterations with 16 candidates of 8 episodes of up to 200 steps is about 300 million environment steps, against 200,000 for TRPO on the same task. Its speed is about 40 seconds per seed on 8 processors.

## How the pendulum gate was reached

The gate was run five times on fresh seed sets. Each failed run led to a diagnosis and a change, and the change was chosen on the tuning seeds 11 to 16 only, never on the seeds of the gate that failed. The failures are recorded here, not hidden.

| Gate seeds | Configuration | Returns | Result |
| --- | --- | --- | --- |
| 1, 2, 3 | 6000 iterations, 1 rollout, step 0.02, noise 0.2 | −161, −197, −243 | not met |
| 21 to 25 | 4000 iterations, 4 rollouts, step 0.05, noise 0.2 | −213, −142, −159, −155, −128 | not met (seed 21) |
| 31 to 35 | 4000 iterations, 8 rollouts, step 0.05, noise 0.2 | −707, −638, −131, −153, −140 | not met (seeds 31, 32) |
| 51 to 55 | 4000 iterations, 8 rollouts, step 0.05, noise 0.2, floor 30 | −153, −703, −114, −167, −150 | not met (seed 52) |
| 61 to 65 | 12,000 iterations, 8 rollouts, step 0.05, noise 0.2, floor 30 | −140, −131, −180, −124, −157 | met |

### What the sweep on the tuning seeds showed

Six tuning seeds (11 to 16), 4000 iterations, mean return of 20 evaluation episodes per seed:

| Configuration | Mean | Worst seed |
| --- | --- | --- |
| 1 rollout, step 0.02, noise 0.2 | −192 | −266 |
| 2 rollouts, step 0.05, noise 0.2 | −169 | −190 |
| 4 rollouts, step 0.05, noise 0.2 | −151 | −170 |
| 8 rollouts, step 0.05, noise 0.2 | −147 | −174 |
| 8 rollouts, step 0.10, noise 0.2 | −241 | −701 (one collapse) |
| 8 rollouts, step 0.05, floor 10 | −146 | −171 |
| 8 rollouts, step 0.10, floor 10 | −234 | −701 (one collapse) |
| 8 rollouts, step 0.05, floor 30 | −146 | −164 |
| 8 rollouts, step 0.10, floor 30 | −148 | −196 |

The sweep also showed that more iterations (8000 instead of 4000) did not change the mean on the tuning seeds, so the run length was raised only after the diagnosis below.

## What the problem was

The problem is not one bad number. The method reached −200 on most seeds with the first configuration, but some seeds stayed on a plateau for a long time, or collapsed. Three causes were found, each with its own evidence.

1. **All candidates of an iteration started from the same state.** The candidates share one random stream per iteration, which is needed: when every candidate drew its own start, the difference between a plus and a minus candidate measured the reset, not the policy, and the pendulum did not learn at all. But one start per iteration makes the update follow that single start. Averaging over several starts (`Rollouts`) fixed most of it: the mean moved from −192 to −147 on the tuning seeds, and the worst seed from −266 to −174.

2. **The step was divided by a spread that shrinks.** The step is scaled by the spread of the top returns. Once the policies agree, the spread is small and the step becomes very large, and the policy jumps out of a good region. With a step of 0.10 one tuning seed collapsed to −701. A floor on the spread (`MinSpread`, the spread is raised to at least this value) removed the collapse at 0.10 and gave the most robust setting at 0.05.

3. **Some seeds stay on a plateau for thousands of iterations.** Seed 52 of the gate set stayed between −760 and −830 from iteration 1 to about 5000 (random play is about −1200), then jumped to −156 at iteration 6000 and reached −134 at 12,000. Its failure at 4000 iterations was not a collapse but a search that had not yet found the swing-up. The run length of the gate was therefore raised to 12,000 iterations. This costs three times the steps, and it is the largest remaining cost of ARS.

Not tested: a larger network did not improve on the tuning seeds in an earlier sweep (16 neurons, −203.6 against −201.3 with 8, at 6000 iterations), and the observation normalization was not varied.

## Checkpoints

`Config.CheckpointEvery` takes a checkpoint after every that many iterations and passes it to `OnCheckpoint`; `ars.Resume` continues from it with the same numbers as a run that never stopped, with any number of workers. See [checkpoints](checkpoints.md#what-ars-offline-and-recurrent-hold-v039).

## Allocations

The budget test (`TestARSAllocationBudget`) counts about 4.3 allocations per environment step on one processor, from the observation normalization and the network evaluation. The budget is 7.

The gate test (`TestARSSolvesPendulum`) fails with the seeds that miss −200, and the cart-pole gate (`TestARSSolvesCartPole`) fails below 475.
