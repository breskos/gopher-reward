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

The `envs` package provides environments whose best policy is known. They are seeded: the same seed gives the same episodes, bit for bit, on the same platform (see [Reproducibility across platforms](#reproducibility-across-platforms)).

| Environment | Constructor | Observation | Actions | Best policy |
| --- | --- | --- | --- | --- |
| Cart-pole (500 steps) | `envs.NewCartPole(r)` | position, velocity, angle, angular velocity | push left, push right | push towards the side the pole leans to: 500 steps |
| Multi-armed bandit | `envs.NewBandit(probs, r)` | constant | one arm each | pull the arm with the highest probability: `BestArm()` |
| Drifting bandit | `envs.NewDriftingBandit(before, after, changeAt, r)` | constant | one arm each | the best arm changes after `changeAt` pulls |
| Contextual bandit | `envs.NewContextualBandit(weights, noise, r)` | context in `[-1, 1]^d` | one action each | `w[k]·x` is largest: `BestAction(x)` |
| Chain with delayed reward | `envs.NewChain(n, r)` | state index | left, right | move right: the goal is reached in `n-1` steps |
| Pendulum (continuous) | `envs.NewPendulum(r)` | cos θ, sin θ, θ̇ | torque in [−2, 2] | keep the rod upright with little torque: about 0 per step |
| Mountain car (continuous) | `envs.NewMountainCar(r)` | position, velocity | engine force in [−1, 1] | reach the flag at 0.45 by swinging: +100 minus the force cost |
| Point with a goal (continuous, goal-conditioned) | `envs.NewPointGoal()` | x, y, goal x, goal y | velocity in [−1, 1]² | reach the goal within 0.05: 0 per step, −1 elsewhere |
| Grid with a goal (discrete, goal-conditioned) | `envs.NewGridGoal(n)` | x, y, goal x, goal y, scaled to [−1, 1] | stay, up, down, right, left | stand on the goal cell: 0 per step, −1 elsewhere |
| Sparse grid (exploration) | `envs.NewSparseGrid(n, maxSteps)` | x, y, scaled to [−1, 1] | up, down, right, left | walk from the corner (0, 0) to the opposite corner: reward 1 there, which ends the episode, 0 elsewhere |

The default rewards are: cart-pole 1 per step; bandits the drawn value; chain 1 for reaching the goal, 0 otherwise. Bandits and the contextual bandit put the drawn value into `reward.Context.Outcome["draw"]`, so a custom reward can use it.

The pendulum's default reward is the Gym cost, negated, so it is between about −16 and 0 per step and the returns are in the thousands. Scale it with `env.ScaleReward` (0.1 works) before policy gradient training; see [policy gradients](policy-gradients.md#continuous-actions). The mountain car's reward is −0.1 per squared unit of force and +100 at the flag. Its goal is sparse, so exploration decides the outcome: with the reward scaled by 0.1, PPO reaches the flag in all 20 evaluation episodes on seed 2 after 300,000 steps, but not on seed 1; SAC with 100,000 steps reached it on neither seed.

The sparse grid has no reward before the goal. On 20×20 with episodes of 200 steps a random walk finds the far corner in about 0.4 % of the episodes; it is the task of the exploration bonus in [package `rnd`](exploration.md).

The cart-pole example in [examples/cartpole](../examples/cartpole) shows the balancing policy with a mean return of 500 over 100 episodes, which the tests require at least 475.

## Running several environments at once

`env.Pool` steps several independent environments side by side, one goroutine per environment for each `Reset` and `Step`. Each environment has its own random source, so a pool is as reproducible as the environments in it. An error of one environment is reported with its index, and the other environments still take their step.

```go
pool, err := env.NewPool(envA, envB, envC, envD)
obs, err := pool.Reset([]*rand.Rand{rngA, rngB, rngC, rngD})
steps, err := pool.Step([][]float64{actA, actB, actC, actD})
```

The benchmarks in `envs` (`go test -bench Pool ./envs`) show when it pays off. On an Apple M6 with 12 cores, a step that costs about 15 µs takes 78 µs for eight environments in the pool, against 123 µs one after another. A cheap step (the pendulum, 130 ns) is slower in the pool: 2.9 µs for eight, because each step starts goroutines. Use the pool for environments whose step costs several microseconds, such as a simulator.

`pg` and `dqn` do not use the pool yet; they step one environment.

## Reproducibility across platforms

A seed fixes every random draw, so a run repeats bit for bit on the same operating system and processor architecture with the same Go version. Across architectures the numbers may differ in the last bits, and a learning run can then take another path. The Go specification lets the compiler fuse a multiplication and an addition into one instruction with a single rounding (FMA); the compiler does this on arm64, ppc64le, s390x and riscv64, and may do it on amd64 built with `GOAMD64=v3`; it does not on the default amd64 or on 386. The library does not prevent the fusion, because that would slow every network down.

What holds on every platform:

- A run repeats bit for bit on the platform it ran on; the tests check this on the platforms of the CI.
- A checkpoint or a saved policy loads on any platform; the files store exact `float64` values.
- A resumed run matches the uninterrupted run when both run on the same platform.

Checked for this guide: the module builds for linux on amd64, arm64, 386 and 32-bit arm, for windows, for js/wasm and without cgo, and `go vet` passes for the 32-bit targets. Running the tests on a second architecture and comparing the numbers is not part of the CI yet.

