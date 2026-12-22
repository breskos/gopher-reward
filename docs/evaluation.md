# Evaluation

The `eval` package runs a policy on an environment and measures it.

```go
policy := func(obs []float64) []float64 {
	if obs[2]+0.5*obs[3] > 0 {
		return []float64{1}
	}
	return []float64{0}
}

s, err := eval.Run(ctx, env, policy, eval.Config{
	Episodes: 100,
	Seed:     1,      // same seed, same episodes
	MaxSteps: 10000,  // zero selects eval.DefaultMaxSteps
	Log:      steps,  // optional: every step is recorded as a transition
})
fmt.Println(s.MeanReturn, s.MeanLength)
```

`Summary` holds the return and the number of steps of every episode, the running mean of the return after every episode, and the means over all episodes. `Run` checks `ctx` before every episode and returns `ctx.Err()` when it is done.

A `Policy` is a function from an observation to an action. It must return an action in the action space of the environment, otherwise `Run` fails with `env.ErrInvalidAction`. A policy is called from one goroutine only.

## Prequential reward

`eval.Prequential` tracks the reward of a stream the way an online learner sees it: every reward is scored before it is used for learning, so the mean of the rewards so far is an honest estimate of what the agent earns online.

```go
var p eval.Prequential
for _, r := range rewards {
	p.Add(r)
}
fmt.Println(p.Mean(), p.Count())
```

A `Prequential` is not safe for concurrent use.
