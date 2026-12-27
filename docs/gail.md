# Imitation with demonstrations (GAIL)

Package `gail` implements generative adversarial imitation learning (Ho and Ermon, 2016). A discriminator learns to tell the expert's state-action pairs from the policy's. The policy is trained by a policy gradient method (`pg.TRPO` or `pg.PPO`) on the reward −log(1 − D(s, a)), which is large where the policy looks like the expert. The environment's own reward is not used.

```go
demos, err := gail.Collect(ctx, env, expertPolicy, 10, seed) // expert pairs
...
res, err := gail.Train(ctx, env, demos, gail.Config{
    Policy: pg.Config{Method: pg.TRPO, TotalSteps: 200000, Rollout: 2048, Seed: seed, Hidden: []int{64, 64}},
    Seed:   seed,
})
```

The discriminator is updated after every rollout, from `pg.Train`'s progress report (a `Policy.Progress` of your own is called after it): it is trained on the rollout's pairs against the same number of expert pairs, sampled from the demonstrations. The discriminator keeps one Adam optimizer for the whole run. Its defaults are 16 hidden neurons, learning rate 1e-3 and 10 steps per rollout, the setting of the gate; the configuration above is the one the gate uses.

## Results

The expert is a TRPO policy trained on the pendulum with the reward scaled by 0.1, as in the TRPO gate. The demonstrations are 10 episodes of the expert's mean action, 2,000 pairs. Both policies are evaluated on the unscaled pendulum over 20 episodes.

| Seed | Expert | GAIL | Difference |
| --- | --- | --- | --- |
| 1 | −175.4 | −168.4 | +7.0 |
| 2 | −171.0 | −205.6 | −34.6 |
| 3 | −159.2 | −176.9 | −17.7 |

The gate asks that the imitator reaches the expert's return within a tolerance of 50. All three seeds are within it.

**Version 2 of the gate, not met.** Under method 2 ([gates](gates.md)), on the confirmation seeds 101 to 110 with the same setting, the difference to the expert has an IQM of −66.4 [−297, −27.5] against −50; seven seeds are within 50 (exactly the 70 % required), three are far off: 102 at −706, 106 at −190 and 109 at −497. Part of it was a bug. The discriminator built a new Adam optimizer at every step, and Adam keeps its moments in the optimizer, so every step was Adam's first: a step of the learning rate times the sign of the gradient, whatever the gradient's size. With one optimizer for the run (`TestDiscriminatorKeepsItsOptimizer` fails without it), the seeds within 50 of the expert went from 8 to 10 of 12 on the development seeds 11 to 16 and 21 to 26, with the same setting.

**Version 3, met at the margin.** The same setting and threshold on the seeds 111 to 120, with the fix: IQM −33 [−103, −14.6] against −50, exactly 70 % of the seeds within 50. Three seeds end far off: 112 at −327, 119 at −124, 116 at −59. GAIL imitates the expert on most seeds and still fails on some; that is the instability of the next section, which the fix made smaller but did not remove.

## Stability

GAIL is adversarial, and its results depend on the discriminator's strength. The configuration was chosen on the tuning seeds 11 to 13, not on the gate seeds. The tables of this section were measured before the optimizer fix, when every discriminator step was a sign step. Tuning showed:

| Discriminator | Seeds 11, 12, 13 (expert −123, −180, −171) |
| --- | --- |
| 64, 64 hidden neurons, rate 3e-4, 1 step | −1069, −268, −869 |
| 64, 64, rate 1e-3, 10 steps | −237, −192, not run |
| 32 hidden neurons, rate 1e-3, 10 steps | −160, −183, −693 |
| 32 hidden neurons, rate 1e-3, 5 steps | −132, −188, −316 |
| **16 hidden neurons, rate 1e-3, 10 steps** | **−132, −212, −181** |

The 16-neuron discriminator has the smallest worst-case gap on the tuning seeds, so it was chosen. The other settings are not robust: a discriminator that is too strong gives no signal to the policy, and one that is too weak does not separate the pairs. Expect to tune the discriminator for a new environment.

The gate test (`TestGAILMatchesTheExpertOnPendulum`) runs the full training and checks each seed. It fails, and names the seeds, if a seed falls out of the tolerance.

## Stability across seeds

The gate uses seeds 1 to 3, and they pass. Six other seeds, 11 to 16, were run afterwards with the same expert and 10 demonstration episodes. The difference of the imitator's return to the expert's return:

| Discriminator | Seeds 11 to 16 | Worst | Mean of the absolute differences |
| --- | --- | --- | --- |
| 16 neurons, rate 1e-3, 10 steps (the gate setting) | −9, −33, −10, −26, **−388**, +18 | −388 | 81 |
| 16 neurons, rate 1e-3, 3 steps | +2, −16, −65, −9, **−1177**, −131 | −1177 | 233 |
| 32 neurons, rate 1e-3, 5 steps | −9, −8, −145, −336, −20, −8 | −336 | 88 |
| 16 neurons, rate 3e-4, 20 steps | 0, −10, +1, −31, **−326**, +6 | −326 | 62 |
| 8 neurons, rate 1e-3, 10 steps | −23, **−384**, −17, −117, **−846**, +18 | −846 | 234 |
| 16 neurons, rate 1e-3, 10 steps, 4096 samples per rollout | −483, −378, −248, −216, −593, −56 | −593 | 329 |

Clipping the discriminator's logit at 3 or at 5 before the reward (`softplus` of the clipped logit) did not change the result: seed 15 stays near −550 at 5. So the reward's size is not the cause.

Two more settings were tried for the policy learner (the discriminator stays at the gate setting):

| Policy learner | Seeds 11 to 16 | Worst |
| --- | --- | --- |
| TRPO with the critic trained on normalized returns (`pg.Config.NormalizeValues`) | −130, −260, −41, −435, −277, −17 | −435 |
| TRPO with 300,000 steps instead of 200,000 | −45, −5, −29, −28, **−94**, **−215** | −215 |

Normalizing the returns makes seed 15 better (−277 instead of −388), but the mean absolute difference rises from 81 to 193, so it stays off. With 300,000 steps the mean absolute difference falls to 69 and seed 15 comes to −94, still outside the tolerance; but seed 16 drops from +18 to −215, so the worst case over the set is not better. The gate setting stays, and the 200,000-step budget is kept.

**Status: open.** Before the optimizer fix seed 15 failed under every setting tried, between 326 and 1177 below its expert (the expert's return is −167; random play is about −1200 on this task). The imitator on that seed finds a policy that the discriminator scores well and the expert does not take. Tuning the discriminator size or rate, the number of its steps or the rollout length does not remove it. The gate on seeds 1 to 3 does not show this, so GAIL should be called unstable across seeds, not solved. Remedies that are not built yet: a gradient penalty on the discriminator (needs second derivatives, which gopher-learn does not provide), an expert with more demonstrations, and a check of the demonstrations' coverage of the action range.

## Not yet

- Discrete actions are not encoded: the demonstrations must have one number per action dimension.
- The reward is a fixed function of the discriminator. A gradient penalty is not in (see the stability section): gopher-learn has no second derivatives.
- Some seeds still end far from the expert (tuning seed 15, gate seed 112). After the optimizer fix, on the development seeds, larger or slower discriminators were worse than the default: {64, 64} at 3e-4 with one step, and {32} at 1e-4 with five, fell 200 to 1,300 below the expert on most seeds.
