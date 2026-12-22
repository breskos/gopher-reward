# Reward functions

A reward function scores a transition as a number. The `reward` package builds them from tested parts, so the logic of what counts as good lives in one place instead of being spread over the service. Environments take a `reward.Reward`, so the same function is used in tests and in production.

```go
type Reward interface {
	Score(c reward.Context) float64
}

type Context struct {
	State     []float64          // observation before the step
	Action    []float64          // action taken
	NextState []float64          // observation after the step
	Done      bool               // the episode ended with this step
	Outcome   map[string]float64 // what the application observed, by name, e.g. {"clicked": 1}
}
```

Any function with this signature can be used as a reward with `reward.Func`.

## Building blocks

**Weighted sum with terms.** `reward.NewSum` adds named, weighted terms. `Breakdown` returns the total and the weighted value of every term, so one can see which part drives the reward. Names must be unique and not empty.

```go
sum, err := reward.NewSum(
	reward.Term{Name: "goal", Weight: 10, Reward: goal},
	reward.Term{Name: "step", Weight: 1, Reward: stepCost},
)
total, parts := sum.Breakdown(c) // parts["goal"], parts["step"]
```

**Penalties for limits.** `reward.NewLimit(cost, budget, penalty)` returns `-penalty * max(0, cost - budget)`, which is zero while the cost stays within the budget. `reward.NewForbid(forbidden, penalty)` returns `-penalty` for a step that is not allowed.

**Clipping.** `reward.NewClip(r, lo, hi)` limits a reward to `[lo, hi]`. Infinite bounds mean no limit.

**Running normalization.** `reward.NewNormalizer(r, eps)` scales rewards to zero mean and unit variance with the running statistics of all rewards it has seen. Its output depends on the order of the calls. Non-finite rewards are returned as zero and not counted. `Stats()` returns the count, mean and standard deviation.

**Potential-based shaping.** `reward.NewShaping(r, potential, gamma)` adds `gamma * potential(next state) - potential(state)`, and zero for the potential after a terminal step. This speeds up learning, and it does not change which policy is best, as long as `gamma` is the discount factor of the agent. The tests check this exactly on a chain: the shaped action values differ from the unshaped ones by `-potential(state)` only.

All constructors return an error for invalid parameters instead of panicking. `reward.Context` slices are shared with the caller: a reward must not modify them.

## Example

The [reward-shaping example](../examples/reward-shaping) combines a sum, a penalty, shaping and clipping, and prints the terms of two steps.
