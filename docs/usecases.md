# Use cases

Five use cases, each with a simulator whose true values are known, a data set in [gopher-reward-data](https://github.com/breskos/gopher-reward-data), a runnable example, and a measurement over several seeds. The question for each is how well the library's methods do against a known answer, and what goes wrong when they do not.

| Use case | Method | Result | Truth | Data set |
| --- | --- | --- | --- | --- |
| [Pricing](#pricing) | three bandit learners, online; off-policy estimates on a log | regret per customer 0.03 to 0.09 after 20,000 customers; estimates cover the truth in 90–98 % of logs | optimal profit 3.397 per customer | `pricing/` |
| [Churn](#churn) | IPS, SNIPS, DR on logged offers | randomized log: coverage 95–98 %; targeted log: coverage near 0 | expected rewards by grid | `churn/` |
| [Inventory](#inventory) | DQN | 1.4 % below the optimum on average (up to 3.4 % on one seed) | exact, value iteration | `inventory/` |
| [Maintenance](#maintenance) | DQN | 2.4 % below the optimum on average | exact, value iteration | `maintenance/` |
| [HVAC](#hvac) | SAC | cost 20 % above the optimum; the thermostat is 2.4 times the optimum | exact, dynamic programming on a grid | `hvac/` |

## Reproducing

The examples need no data files: each builds its simulator and learns in memory.

```bash
go run ./examples/pricing
go run ./examples/churn
go run ./examples/churn -targeted
go run ./examples/inventory
go run ./examples/maintenance
go run ./examples/hvac
```

The measurements in this document are from the test `TestUseCaseReport`, one part at a time:

```bash
USECASE_PART=pricing go test -v -run TestUseCaseReport -timeout 90m ./internal/usecase
```

Parts: `pricing`, `churn`, `inventory`, `maintenance`, `hvac`. Each part prints its own lines; the numbers below are those lines, averaged over the seeds stated.

The simulators are in [internal/usecase](../internal/usecase), and the data sets are written by [internal/datagen](../internal/datagen). The data tests in [internal/datatest](../internal/datatest) check every stored truth against the simulator, and the stored optimal values against the Bellman equation.

## Pricing

A shop sets one of four prices (4, 6, 8, 10) for each customer. Two segments buy with probabilities sigmoid(a_s − 0.4·price), with a_0 = 3.5 and a_1 = 1.8. Segment 0 is best served at 8, segment 1 at 4. The expected profit per customer at the best prices is 3.397; the simulator gives every policy an exact value.

Example: [examples/pricing](../examples/pricing).

### Online learning

Learners see the segment (as the features 1 and segment) and the sold profit. The regret is the expected profit given up against the best price of the segment, measured in expectation and not on the sampled outcomes. The table shows the mean over the last tenth of 20,000 customers.

| Learner | Setting | Seeds 1–5 (chosen) | Seeds 6–10 (checked) |
| --- | --- | --- | --- |
| epsilon-greedy (ε 0.1) | — | 0.068 ± 0.028 | 0.085 ± 0.006 |
| LinUCB | bonus 0.5 (bandit default) | 0.505 ± 0.118 | 0.358 ± 0.250 |
| LinUCB | bonus 5 | 0.038 ± 0.021 | 0.028 ± 0.026 |
| LinUCB | bonus 10 | 0.033 ± 0.031 | 0.009 ± 0.013 |
| Thompson | scale 0.5 (bandit default) | 0.357 ± 0.282 | 0.351 ± 0.211 |
| Thompson | scale 5 | 0.031 ± 0.007 | 0.031 ± 0.011 |
| Thompson | scale 10 | 0.072 ± 0.006 | 0.069 ± 0.010 |

**Lesson: the exploration scale has to match the size of the rewards.** The bandit defaults (bonus 0.5, scale 0.5) come from examples with rewards between 0 and 1. Here the profits are up to 10, and both LinUCB and Thompson stay on a poor price for a large share of seeds. Scale 5 was chosen on seeds 1 to 5 for both learners and holds on seeds 6 to 10. LinUCB would have done slightly better with 10 on the checked seeds; a single value is used for both learners, so 5 is the default. Epsilon-greedy does not depend on the scale and is the most stable of the three, but it keeps exploring at a cost of about 0.07 per customer.

Thompson with the default scale is the example of a method that looks sound and is not: its last-tenth regret is 0.36 ± 0.28, so a single run can be near the best price or 0.8 away.

### Offline evaluation of prices

A logging policy shows the preferred price of each segment with probability 0.775 and each other price with 0.075; its propensities are exact. Candidate policies are judged on 20,000 logged customers by IPS, SNIPS and DR, with 300-sample bootstrap intervals. The truth is the expected profit of each candidate.

Over 60 logs (different seeds), the estimators agree with the truth:

| Candidate | Estimator | Bias | RMSE | Coverage of the 95 % interval |
| --- | --- | --- | --- | --- |
| fixed price 4 | IPS / SNIPS / DR | +0.002 / +0.004 / +0.005 | 0.064 / 0.031 / 0.030 | 0.97 / 0.92 / 0.90 |
| fixed price 6 | IPS / SNIPS / DR | +0.004 / +0.005 / +0.005 | 0.063 / 0.060 / 0.053 | 0.95 / 0.97 / 0.98 |
| fixed price 8 | IPS / SNIPS / DR | +0.010 / +0.018 / +0.012 | 0.113 / 0.089 / 0.082 | 0.97 / 0.97 / 0.97 |
| fixed price 10 | IPS / SNIPS / DR | +0.003 / +0.002 / −0.002 | 0.133 / 0.113 / 0.103 | 0.90 / 0.95 / 0.93 |
| best price per segment (oracle) | IPS / SNIPS / DR | +0.014 / +0.009 / +0.010 | 0.106 / 0.072 / 0.070 | 0.97 / 0.92 / 0.93 |

Coverage over 60 logs has a standard error of about 0.03, so 0.90 to 0.98 is consistent with 95 %. DR has the smallest error for the low prices; IPS has the largest error everywhere, since its weights vary most. The price 10 is shown rarely (propensity 0.075) and is the hardest to judge. In one of the example's logs the IPS interval for price 10 misses the truth; that is the expected miss rate.

## Churn

A subscription service offers nothing, a 10 % or a 20 % discount to customers who might leave. Staying earns 10 minus the cost of the offer (0, 1 or 2.5). An offer helps low-usage customers more. The truth for each policy is computed on a 400 × 400 grid over tenure and usage.

Example: [examples/churn](../examples/churn), with `-targeted` for the second log.

### Randomized log

Each customer gets each offer with probability 1/3. Over 100 logs of 5000 decisions:

| Policy | Estimator | Bias | RMSE | Coverage |
| --- | --- | --- | --- | --- |
| never offer | IPS / SNIPS / DR | +0.010 / −0.003 / −0.004 | 0.143 / 0.128 / 0.126 | 0.98 / 0.95 / 0.95 |
| always 20 % | IPS / SNIPS / DR | −0.024 / −0.002 / −0.003 | 0.127 / 0.070 / 0.081 | 0.95 / 0.97 / 0.97 |
| 20 % to low usage | IPS / SNIPS / DR | −0.014 / −0.001 / −0.001 | 0.151 / 0.092 / 0.103 | 0.95 / 0.96 / 0.96 |
| 10 % to short tenure | IPS / SNIPS / DR | +0.013 / −0.001 / +0.004 | 0.153 / 0.110 / 0.107 | 0.96 / 0.97 / 0.96 |

Coverage is at the nominal 95 % for all policies and estimators. SNIPS and DR have the smallest errors for these policies; IPS the largest.

### Targeted log

Nothing above tenure 0.5, a 20 % discount below it, always. Most actions are never shown to most customers, so the target policies have no support in the log. Over 100 logs:

| Policy | IPS bias | DR bias | SNIPS bias | Coverage (IPS / SNIPS / DR) |
| --- | --- | --- | --- | --- |
| never offer | −2.34 | −0.82 | +0.89 | 0.00 / 0.00 / 0.00 |
| always 20 % | −3.12 | +2.04 | −0.48 | 0.00 / 0.00 / 0.00 |
| 20 % to low usage | −2.95 | +0.37 | +0.22 | 0.00 / 0.24 / 0.00 |
| 10 % to short tenure | −2.65 | −2.65 | +0.57 | 0.00 / 0.00 / 0.00 |

**Lesson: the estimators are only as good as the overlap.** Here the intervals are narrow and wrong: their width reflects the sample, not the missing actions. Before trusting an off-policy estimate, check that the logged decisions cover the actions the target policy would take in the same contexts. The library does not check this for you; the propensities in the log are the place to look, and a propensity of zero for an action that the target uses is a failure, not a missing value.

## Inventory

A product is held up to 20 units. Orders of up to 10 units arrive at once; demand is Poisson with mean 3; orders cost 2 per unit, holding 1 per unit left over, a shortage 5 per unit; discount 0.95. Episodes start at stock 2 and last 200 periods. The exact optimum comes from value iteration.

Example: [examples/inventory](../examples/inventory). DQN trains for 60,000 steps with the reward scaled by 0.1 and the best checkpoint of 20 greedy episodes checked every 5,000 steps (`KeepBest`); the evaluation uses 2,000 episodes from stock 2.

| Seed | Optimal (exact) | DQN | Best base-stock (S = 4) |
| --- | --- | --- | --- |
| 1 | −164.19 | −167.31 | −164.05 |
| 2 | −164.19 | −169.69 | −163.87 |
| 3 | −164.19 | −165.16 | −164.08 |
| 4 | −164.19 | −164.76 | −163.58 |
| 5 | −164.19 | −165.60 | −164.85 |
| mean over seeds | −164.19 | −166.5 ± 2.0 | −164.1 ± 0.5 |

Random orders score about −469. The DQN policy is 1.4 % below the optimum on average and 3.4 % below on seed 2. The base-stock policy with level 4 is exact-optimal from stock 2 (its exact value is −164.19, the same as the optimum).

**Lesson: check the simple rule first.** For this model the optimal policy is a base-stock rule with level 4, and the learner needs 60,000 steps to get close to it. The use case is useful as a test of the learner, not as a case where learning is needed. The start stock matters: from stock 10 every policy in the family gives the same first order (zero), so the comparison would not distinguish them, which is why the start is 2.

## Maintenance

A machine's wear rises from 0 to 10. Running earns 2 minus 0.15 per wear level and fails with probability 0.02 + 0.1·(wear/10)²; a failure costs 30. A service costs 4 and resets the wear. Discount 0.95. The exact optimum comes from value iteration.

Example: [examples/maintenance](../examples/maintenance).

| Seed | Optimal (exact) | DQN | Best threshold (service at wear 5) |
| --- | --- | --- | --- |
| 1 | 11.22 | 10.57 | 11.08 |
| 2 | 11.22 | 11.05 | 11.43 |
| 3 | 11.22 | 10.77 | 11.04 |
| 4 | 11.22 | 11.38 | 11.45 |
| 5 | 11.22 | 10.97 | 10.99 |
| mean over seeds | 11.22 | 10.95 ± 0.30 | 11.20 ± 0.22 |

Random actions score about −27. The learned policy is 2.4 % below the optimum on average. The threshold at wear 5 is exact-optimal from a new machine (exact value 11.22). The per-seed threshold values are simulations of the same policy and differ from its exact value by the simulation error of 200 episodes.

**Lesson: as for inventory, the optimum has a simple structure.** A threshold rule, tuned on the exact values, is as good as the learner. The DQN gap of 2.4 % is what the learner pays for not knowing the structure.

## HVAC

A room's temperature follows the outdoor temperature (1 to 11 °C over a day) and a heater with power u in [0, 1] adds up to 3 °C an hour, with noise of 0.2 per hour. The reward is −(0.5·u + (T − 21)²) per hour; a day has 48 hours. This is a continuous control problem.

Example: [examples/hvac](../examples/hvac). SAC trains for 60,000 steps with the reward scaled by 0.1; the evaluation uses 2,000 days with the unscaled environment.

The observation is the room temperature, the outdoor temperature, the hour of the day as a sine and a cosine, and the share of the 48 hours that has passed. The last feature is needed: without it a second day looks like the first, and the state is not Markov.

| Method | Mean return per day (3 seeds) |
| --- | --- |
| optimal, dynamic programming on a grid | −36.5 ± 0.2 (exact −36.7) |
| SAC | −43.8 ± 0.4 |
| thermostat (full power below 21 °C) | −88.4 ± 0.4 |
| best constant power (0.75) | −277.6 ± 2.2 |
| heater off | −9293 ± 12 |

The exact optimum is computed by backward induction on a grid of 0.05 °C, with linear interpolation of the values and 21-point Gaussian quadrature for the noise. Its simulated return agrees with the exact value within the simulation error (checked in the tests on 6,000 days).

SAC is 7 units below the optimum (about 20 % of its cost) and twice as good as the thermostat. The thermostat is 2.4 times the optimal cost, the constant power is far worse: the room needs heating in the early morning and can be let go in the afternoon, which only a time-aware policy can do.

**Lessons:**
- The observation must be Markov. Without the elapsed-time feature the policy cannot tell the two days apart.
- The reward scale matters for SAC as well as for DQN: with rewards of about −27 an hour, the first version of SAC learned worse than the thermostat (−1706 against −1315 on one seed). Scaling by 0.1 fixed it.
- The model was first too easy: with a heater of 1.5 °C an hour, full power was almost optimal and every method learned the same thing. The heater was made stronger so that the schedule matters.

## What the measurements do not show

- All simulators are our own models. The results say how well the methods work on these models, with these costs and noise; they do not say how they would do on real shop, subscription, inventory, machine or building data.
- The MDP and HVAC results are over 5 seeds (3 for HVAC). The spread is shown; a larger study would narrow it.
- The learners are not tuned per use case, beyond the exploration scales above, the reward scaling and the checkpoint selection. Better settings may close the gaps.
- The bandit and churn results use 100 logs for coverage, the pricing results 60; the coverage numbers carry a standard error of about 0.02 to 0.03.
