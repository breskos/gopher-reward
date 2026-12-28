# Bandits

A bandit learner chooses an action for a context, sees the reward of that action only, and learns from it. Each learner keeps one linear model per action, a ridge regression that is updated one record at a time, and differs in how it explores.

```go
cfg := bandit.Config{Actions: 4, Dim: 3, Seed: 42}

l, err := bandit.NewLinUCB(cfg, 0.5) // or NewEpsilonGreedy(cfg, 0.1), NewThompson(cfg, 1)
if err != nil {
	return err
}

c, err := l.Act(x) // x: the context, 3 features
if err != nil {
	return err
}
// ... apply c.Action, observe reward r ...
if err := l.Update(x, c.Action, r); err != nil {
	return err
}
```

`Act` returns the action together with `Probability`, the probability the policy gave it. Those probabilities are what [off-policy evaluation](ope.md) needs. `Probabilities(x)` returns the whole distribution of the policy in a context.

Add a constant feature to the context to learn an intercept. `Config.Lambda` is the ridge regularization (default 1): a larger value makes the models trust the data less.

## Learners

| Learner | Choice | Probability of the chosen action | Explores by |
| --- | --- | --- | --- |
| `EpsilonGreedy(cfg, ε)` | best predicted reward, with probability ε a uniform random action | `(1-ε)·[greedy] + ε/K` (closed form) | random actions |
| `LinUCB(cfg, α)` | highest `θ_aᵀx + α·√(xᵀA_a⁻¹x)` | 1 for the chosen action, 0 otherwise | the width of the confidence bound |
| `Thompson(cfg, s)` | best of one draw per action from `N(θ_a, s²·A_a⁻¹)` | exact, by quadrature (see below) | posterior sampling |

`A_a = λI + Σ x xᵀ` over the records of action `a`, `θ_a = A_a⁻¹ Σ r x`. The inverse is updated with the Sherman-Morrison formula in O(d²) per record.

**Notes on the logging probabilities.** LinUCB is deterministic: a log made with it has no overlap, and off-policy evaluation cannot judge other policies on it. Use epsilon-greedy or Thompson sampling when the log will be evaluated later. Thompson's probabilities are exact up to the quadrature (about 1e-9), deterministic and cost about 60 µs per context with four actions. Each action's score in a context is a normal variable with mean `θ_aᵀx` and standard deviation `s·√(xᵀA_a⁻¹x)`. Because the scores of different actions are independent, the probability that action `a` wins is the one-dimensional integral `∫ φ_a(s) ∏_{b≠a} Φ_b(s) ds`, which is evaluated by Simpson's rule on a grid of 400 intervals. Every probability is at least 1e-12, so no logged propensity is zero.

Learners are not safe for concurrent use; the production agent of v0.5 will take care of that.

## Actions described by features

When the candidates of a decision are described by features (a price with
the features of the customer, an offer with its category), one model of the
reward of a feature vector serves all of them, and what is learned about one
price carries over to its neighbours. `features[a]` is the vector of candidate
`a`; the number of candidates may change from one decision to the next.

| Learner | Model | Choice |
| --- | --- | --- |
| `NewSharedLinUCB(SharedConfig{Dim, Lambda, Alpha})` | one ridge model θ over the features | highest `θᵀf + α·√(fᵀA⁻¹f)` |
| `NewNeuralLinear(NeuralConfig{Dim, Hidden, Alpha, ...})` | a network for the reward, and a ridge model on its last hidden layer | highest bound of the ridge head |
| `NewNeuralUCB(NeuralConfig{Dim, Hidden, Alpha, ...})` (v0.41) | a network for the reward | highest `f(x) + α·√(Σ g²/Z)`, with `g` the gradient of the network with respect to all its weights |

```go
l, _ := bandit.NewSharedLinUCB(bandit.SharedConfig{Dim: 4, Alpha: 2})
c, _ := l.Act(features)            // features[a] is the vector of candidate a
_ = l.Update(features[c.Action], reward)
```

`NeuralLinear` trains its network every `TrainEvery` rewards on all rewards
kept (at most `MaxData`) and then refits the head. It is the neural-linear form
of a neural bandit: the confidence bound is taken on the last layer only.

`NeuralUCB` is the neural bandit of Zhou, Li and Gu (2020). The bound of a
candidate is `f(x) + α·√(Σ_j g_j²/Z_j)`, where `g = ∇θ f(x)` is the gradient
of the network's output with respect to every weight and bias
(`nn.Network.ParameterGradient` of gopher-learn v0.21) and `Z = λ + Σ g²` sums
the squared gradients of the candidates whose rewards were learned. `Z` is the
diagonal of the paper's matrix `λI + Σ g gᵀ`, which has one row per weight; the
diagonal is the approximation the paper's own code uses. `Width(f)` returns the
square root. The network trains as in `NeuralLinear`, with the same
`NeuralConfig`; before its first training the mean is the untrained network's output.
`Write` and `ReadNeuralUCB` store and restore it exactly.

**Measured (v0.41, [gates](gates.md)).** On the bump task, NeuralUCB reached
0.996 to 0.998 of the oracle's reward over the last 500 of 3,000 rounds on
every confirmation seed (gate met, IQM 0.997). Over all 3,000 rounds, which
counts what exploring costs, it reached 0.80 to 0.95 and the neural-linear
model 0.96 to 0.97: the head of the neural-linear model learns from every
reward, while the mean of NeuralUCB changes only when the network trains.
Training every 10 rewards brought NeuralUCB to 0.94 to 0.96 on the development
seeds, still below the neural-linear model. On this task the neural-linear
model is the better choice; NeuralUCB is there for rewards whose structure the
last layer cannot separate.

**Logging and off-policy evaluation.** A decision with a fixed number of
candidates is flattened into one context with `bandit.Flatten`; the
transition log stores it as `State`. `bandit.FeaturePolicy(l, dim)` and
`bandit.SharedRewardModel(l, dim)` adapt a feature learner to the target
policy and the reward model of [`ope.IPS`, `ope.SNIPS` and `ope.DR`](ope.md).
Both learners are deterministic, so a log made with them has no overlap; log
with a randomized policy when the log will be evaluated.

**Measured (v0.32, [gates](gates.md)).** On a pricing task with 20 prices, a
customer segment and a revenue linear in `(1, p, p², s·p²)`, the shared model
needed a median of about a quarter of the rounds that separate per-price models
need to reach 99 % of the optimal revenue (IQM of the ratio 0.28, nine of ten
seeds below 1); 95 % is met by both within the first 200 rounds, so 99 % is the
level that tells them apart. With `Alpha` 1 the separate models never try the
higher prices. On a non-linear reward (a bump in three features, ten
candidates) the neural-linear model reached 0.998 of the oracle's reward over
the last 500 of 3,000 rounds, the shared linear model on the raw features 0.62.

## Actions in an interval

`bandit.NewInterval(IntervalConfig{Low, High, ...})` (v0.33) chooses a number
in an interval, a price or a dose, with an adaptive partition: each round plays
a point drawn uniformly from the leaf with the highest upper confidence bound
(mean reward plus `Alpha·√(2 ln t / n)`), and a leaf is cut into halves once it
has `SplitAfter` rewards (default 32, at most `MaxDepth` halvings). Regions
with high rewards are cut finer than the others. `Leaves`, `Best` and the
choice's bounds show the partition.

```go
b, _ := bandit.NewInterval(bandit.IntervalConfig{Low: 0, High: 10, Alpha: 4, Seed: 1})
c := b.Act()                       // c.Action in [0, 10]
_ = b.Update(c.Action, revenue)
```

`Alpha` should be about the range of the rewards: with rewards between 0 and
10, `Alpha` 1 explores too little and can settle on a poor region.

**Probabilities for off-policy evaluation.** `IntervalChoice.Probability` is
the probability of the chosen leaf, `(1 − Epsilon)` for the leaf with the
highest bound plus `Epsilon` times the leaf's share of the interval;
`IntervalChoice.Density` is that probability divided by the leaf's width, the
density of the action, since the point is uniform within its leaf. With
`Epsilon` 0 the leaf is chosen deterministically and the other leaves have
density 0, so set `Epsilon` above 0 when the log will be evaluated.

**Measured (v0.33).** On a pricing task over [0, 10] with a known optimal
price, the regret of the adaptive partition over 5,000 rounds was 0.07 of a
fixed grid's with as many intervals as the partition ended with (IQM of the
ratio, all ten seeds below 0.15).

## Saving

`bandit.Write` and `bandit.Read` store the epsilon-greedy, LinUCB and Thompson learners. The learners over feature vectors and intervals have their own (v0.39): `SharedLinUCB.Write` with `bandit.ReadSharedLinUCB`, `NeuralLinear.Write` with `bandit.ReadNeuralLinear` (the configuration, the network with its optimizer state, the linear head, the rewards kept and the counters), and `Interval.Write` with `bandit.ReadInterval` (the configuration and every leaf with its statistics and samples). Each keeps the random source, so a read learner makes the same choices as the one that was written; the readers refuse unknown fields, another version and states that do not fit the configuration.

## Quality

The tests play every learner against a contextual bandit with a linear reward (four actions, three features, noise 0.1) for 4000 rounds. Over the last 1000 rounds, LinUCB and Thompson sampling have a mean regret below 0.02, epsilon-greedy with ε = 0.1 stays near its exploration floor of 0.1 times the regret of a random policy, and the regret falls as the models learn. Linear algebra is checked against a direct matrix inversion after 500 updates.

## Example

[examples/bandit-ope](../examples/bandit-ope) plays the three learners and then evaluates the learned policy on a log of another policy.
