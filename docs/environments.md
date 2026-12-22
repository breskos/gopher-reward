# Environments and spaces

An agent acts in an environment. The environment starts an episode with `Reset`, returns an observation, takes an action with `Step` and answers with the observation, the reward and whether the episode ended.

```go
e, err := envs.NewCartPole(nil) // nil: the default reward, 1 per step
if err != nil {
	return err
}
rng := rand.New(rand.NewPCG(42, 1)) // every random draw comes from this source
obs, err := e.Reset(rng)
if err != nil {
	return err
}
for {
	st, err := e.Step([]float64{1}) // push right
	if err != nil {
		return err
	}
	obs = st.Observation
	if st.Done() {
		break // Terminated: the pole fell or the cart left the track; Truncated: the limit was hit
	}
}
```

## Interface

```go
type Env interface {
	ObservationSpace() space.Space
	ActionSpace() space.Space
	Reset(rng *rand.Rand) ([]float64, error)
	Step(action []float64) (Step, error)
}

type Step struct {
	Observation []float64
	Reward      float64
	Terminated  bool // the episode ended on its own terms: goal reached or failure
	Truncated   bool // the episode was cut by a limit
}
```

`Step` returns `env.ErrNotReset` before the first `Reset`, `env.ErrEpisodeOver` after the end of an episode, and an error wrapping `env.ErrInvalidAction` for an action outside the action space. Environments are not safe for concurrent use: give each goroutine its own environment.

## Spaces

The `space` package describes what is observed and what can be done:

| Space | Values | `Width` (length a network sees) |
| --- | --- | --- |
| `space.NewDiscrete(n)` | one index in `{0, …, n-1}`, passed as a slice of length 1 | `n`: `Encode` gives the one-hot vector |
| `space.NewBox(low, high)` | a vector with `low[i] <= x[i] <= high[i]`, bounds finite | the length of the vector |

Every space has `Contains`, `Sample(rng)` and `Encode`, which returns an error for a value outside the space. `NewBox` rejects infinite bounds, so `Sample` always works.

## Wrappers

Wrappers change an environment without changing its code:

- `env.TimeLimit(e, maxSteps)` truncates an episode after `maxSteps` steps.
- `env.ScaleObservation(e)` scales a box observation linearly from its bounds to `[-1, 1]`. Values outside the bounds are clipped. The observation space of the wrapper is `[-1, 1]^n`.
- `env.ScaleReward(e, factor)` multiplies every reward by `factor`.

## Test environments

The `envs` package provides environments whose best policy is known. They are seeded: the same seed gives the same episodes, bit for bit.

| Environment | Constructor | Observation | Actions | Best policy |
| --- | --- | --- | --- | --- |
| Cart-pole (500 steps) | `envs.NewCartPole(r)` | position, velocity, angle, angular velocity | push left, push right | push towards the side the pole leans to: 500 steps |
| Multi-armed bandit | `envs.NewBandit(probs, r)` | constant | one arm each | pull the arm with the highest probability: `BestArm()` |
| Drifting bandit | `envs.NewDriftingBandit(before, after, changeAt, r)` | constant | one arm each | the best arm changes after `changeAt` pulls |
| Contextual bandit | `envs.NewContextualBandit(weights, noise, r)` | context in `[-1, 1]^d` | one action each | `w[k]·x` is largest: `BestAction(x)` |
| Chain with delayed reward | `envs.NewChain(n, r)` | state index | left, right | move right: the goal is reached in `n-1` steps |

The default rewards are: cart-pole 1 per step; bandits the drawn value; chain 1 for reaching the goal, 0 otherwise. Bandits and the contextual bandit put the drawn value into `reward.Context.Outcome["draw"]`, so a custom reward can use it.

The cart-pole example in [examples/cartpole](../examples/cartpole) shows the balancing policy with a mean return of 500 over 100 episodes, which the tests require at least 475.
