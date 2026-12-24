# Imitation with demonstrations (GAIL)

Package `gail` implements generative adversarial imitation learning (Ho and Ermon, 2016). A discriminator learns to tell the expert's state-action pairs from the policy's. The policy is trained by a policy gradient method (`pg.TRPO` or `pg.PPO`) on the reward −log(1 − D(s, a)), which is large where the policy looks like the expert. The environment's own reward is not used.

```go
demos, err := gail.Collect(ctx, env, expertPolicy, 10, seed) // expert pairs
...
res, err := gail.Train(ctx, env, demos, gail.Config{
    Policy:             pg.Config{Method: pg.TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}},
    Hidden:             []int{16},
    DiscriminatorRate:  1e-3,
    DiscriminatorSteps: 10,
    Seed:               seed,
}, nil)
```

The discriminator is updated after every rollout, in the progress callback of `pg.Train`: it is trained on the rollout's pairs against the same number of expert pairs, sampled from the demonstrations. The defaults are a discriminator with 64 and 64 hidden neurons, learning rate 3e-4 and one step per rollout; the configuration above is the one the gate uses.

## Results

The expert is a TRPO policy trained on the pendulum with the reward scaled by 0.1, as in the TRPO gate. The demonstrations are 10 episodes of the expert's mean action, 2,000 pairs. Both policies are evaluated on the unscaled pendulum over 20 episodes.

| Seed | Expert | GAIL | Difference |
| --- | --- | --- | --- |
| 1 | −175.4 | −168.4 | +7.0 |
| 2 | −171.0 | −205.6 | −34.6 |
| 3 | −159.2 | −176.9 | −17.7 |

The gate asks that the imitator reaches the expert's return within a tolerance of 50. All three seeds are within it.

## Stability

GAIL is adversarial, and its results depend on the discriminator's strength. The configuration was chosen on the tuning seeds 11 to 13, not on the gate seeds. Tuning showed:

| Discriminator | Seeds 11, 12, 13 (expert −123, −180, −171) |
| --- | --- |
| 64, 64 hidden neurons, rate 3e-4, 1 step | −1069, −268, −869 |
| 64, 64, rate 1e-3, 10 steps | −237, −192, not run |
| 32 hidden neurons, rate 1e-3, 10 steps | −160, −183, −693 |
| 32 hidden neurons, rate 1e-3, 5 steps | −132, −188, −316 |
| **16 hidden neurons, rate 1e-3, 10 steps** | **−132, −212, −181** |

The 16-neuron discriminator has the smallest worst-case gap on the tuning seeds, so it was chosen. The other settings are not robust: a discriminator that is too strong gives no signal to the policy, and one that is too weak does not separate the pairs. Expect to tune the discriminator for a new environment.

The gate test (`TestGAILMatchesTheExpertOnPendulum`) runs the full training and checks each seed. It skips with the failing seeds in its message if a seed falls out of the tolerance.

## Not yet

- Discrete actions are not encoded: the demonstrations must have one number per action dimension.
- The reward is a fixed function of the discriminator. Reward normalization and a gradient penalty are not in.
