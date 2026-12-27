# Offline learning

The `offline` package learns from a log of transitions that already exists, the
data a service recorded, without touching the environment during learning. The
logs carry the probability of every logged action (`transition.Transition.Probability`),
so the off-policy estimators in [`ope`](ope.md) can check the result before it goes live.

| Function | Actions | Method |
|---|---|---|
| `offline.BehaviourCloning` | discrete or `space.Box` | supervised copy of the log; the baseline |
| `offline.MARWIL` | discrete or `space.Box` | advantage-weighted cloning: copies the logged actions in proportion to how much better than usual they turned out |
| `offline.TrainDiscrete` with `CQL` | discrete | conservative Q-learning: penalizes the values of actions the log does not show |
| `offline.TrainDiscrete` with `IQL` | discrete | implicit Q-learning: expectile values, advantage-weighted policy |
| `offline.TrainDiscrete` with `BCQ` | discrete | batch-constrained Q-learning: maximizes only over the actions the behaviour model makes plausible |
| `offline.TrainContinuousIQL` | `space.Box` | implicit Q-learning with a tanh-squashed actor |
| `td3.TrainOffline` with `BehaviourWeight` | `space.Box` | TD3+BC: the TD3 policy gradient plus an imitation term |
| `td3.TrainOffline` with `ConservativeWeight` | `space.Box` | TD3 critics with the conservative penalty of CQL |

A runnable version, with behaviour cloning, CQL and IQL on a log of random play, is in [examples/offline](../examples/offline).

## Example

```go
data := ...                                  // []transition.Transition from your log
res, err := offline.TrainDiscrete(ctx, data, 2, offline.DiscreteConfig{
    Algorithm: offline.CQL, TotalSteps: 20_000, Seed: 1,
})
policy := res.Policy()                      // an eval.Policy: the chosen action as a one-element slice
```

For continuous actions:

```go
box, _ := space.NewBox([]float64{-2}, []float64{2})
res, err := td3.TrainOffline(ctx, data, box, td3.Config{
    TotalSteps: 20_000, BehaviourWeight: 2.5, Seed: 2,
})
action := res.Policy()(obs)
```

## Checks

The CQL, IQL and continuous learners are tested against the behaviour cloning baseline on
logs with a known answer. The numbers below come from the tests (seed 1 for the logs and the learners,
evaluation on fresh episodes).

| Setting | Log | Behaviour cloning | Offline learner |
|---|---|---|---|
| Cart-pole, random play | 200 episodes, 4,550 transitions | 21.2 | CQL 160.3, IQL 498.8, BCQ 295.6 |
| Pendulum, noisy online TD3 | 40 episodes, 8,000 transitions | — | TD3+BC −181.6, TD3+BC with conservative critic −183.6, continuous IQL −191.2 |

The random-play cart-pole log is the hard case: behaviour cloning copies random play
(about 21 per episode), while the value learners find the balancing policy. The gates
(`TestOfflineLearnersBeatBehaviourCloningOnRandomPlay` and `TestBCQBeatsBehaviourCloningOnRandomPlay`)
require CQL, IQL and BCQ at least 100 to 150, and behaviour cloning at most 60.

Two results that came out differently from what the papers suggest, recorded so they
are not forgotten:

- **BCQ is weaker than IQL on random play** (296 against 499 with 40,000 steps). Its
  threshold restricts the maximization to the actions the behaviour model finds
  likely, and on random play that model is close to uniform, so the restriction
  removes little and the values are noisy.
- **A log of a half-good, half-opposite policy is easy for behaviour cloning.** The good
  episodes are long and carry most transitions, so the majority action is the right one
  and behaviour cloning reaches 500. The value learners are not better here, so they
  are not the answer to every log.
- **The conservative penalty alone does not hold the pendulum.** Without the imitation
  term the policy leaves the log: about −1,500, −820 and −1,250 for the penalty weights
  0.1, 5 and 1. With TD3+BC it works (−184). The penalty is useful as an addition to
  the imitation term, not as a replacement.

## Advantage-weighted cloning (MARWIL)

`offline.MARWIL` (v0.28) is behaviour cloning that weights every logged step by
`exp(β·A/c)`, clipped at `MaxWeight`. The advantage `A = G − V(s)` is the
discounted Monte Carlo return of the step minus a learned value of its state,
and `c` is the square root of a moving average of `A²`, so `β` does not depend
on the scale of the rewards. With `Beta` 0 it is plain cloning. An episode of
the log ends at `Done` or where a step's `NextState` is not the next step's
`State`, so the log must keep the steps of an episode in order.

```go
cloned, err := offline.MARWIL(ctx, data, actionSpace, offline.MARWILConfig{Beta: 1, Seed: 1})
```

On logs of random cart-pole play (200 episodes per seed, confirmation seeds 101
to 110), MARWIL's greedy return was 6.8 times that of behaviour cloning (IQM
of the ratio, bootstrap interval [5.2, 12.5], every seed above 2); cloning
copies the random play, about 15 to 47, MARWIL reaches 74 to 430
(`offline` `TestMARWILGate`, [gates](gates.md)).

## Off-policy evaluation

`TestOffPolicyEstimateAgreesWithTheTruth` trains CQL on a contextual bandit with a
random log, collects a held-out log of an ε-greedy version of the policy (ε = 0.2, so
the propensities are known), and compares the doubly robust estimate with the policy's
own average reward on 20,000 fresh contexts:

- truth 0.4229
- IPS 0.4308, 95 % interval [0.4155, 0.4503]
- DR 0.4273, 95 % interval [0.4138, 0.4424]

The test requires DR within 0.03 of the truth. Cart-pole is not used for this check,
because its reward is 1 at every step whatever the policy does, so it cannot show a
disagreement.

## Checkpoints

Every learner takes a checkpoint after every `CheckpointEvery` gradient steps and passes it to `OnCheckpoint`; `ResumeBehaviourCloning`, `ResumeDiscrete`, `ResumeContinuousIQL` and `ResumeMARWIL` continue from it on the same log, with the same networks as a run that never stopped. See [checkpoints](checkpoints.md#what-ars-offline-and-recurrent-hold-v039).

## Limits

- Offline learning is only as good as the coverage of the log. A policy that goes
  to states the log never shows is not corrected by any method here; the held-out
  check with the estimator is the guard.
- `offline` learns from transitions. Logs of whole episodes are split into transitions
  first; the recurrent variants are not offline yet.
- Imitation learning from expert demonstrations without rewards is not in the
  repository. GAIL was built in v0.18 and removed in v0.39: without a gradient penalty on the discriminator, which needs second derivatives that gopher-learn does not provide, the imitator stayed unstable across seeds (version 3 of its gate met only at the margin, three of ten seeds far from the expert).
