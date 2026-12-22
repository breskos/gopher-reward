# Cart-pole

Compares a random policy with a balancing policy on the cart-pole environment: the balancing policy pushes towards the side the pole leans to and keeps it up for the full 500 steps.

The example shows how to:

- create a seeded environment with the default reward,
- run policies with `eval.Run` and read the returns, lengths and running mean,
- record every step in a `transition.Log` and save it as versioned JSON.

```
go run . -episodes 100 -out transitions.json
```

Expected output (the random policy falls after about 20 steps; the balancing policy reaches the 500-step limit in every episode):

```
random policy:    mean return   21.9, mean length   21.9
balancing policy: mean return  500.0, mean length  500.0
saved 50000 transitions to transitions.json
```

See [docs/environments.md](../../docs/environments.md), [docs/evaluation.md](../../docs/evaluation.md) and [docs/transitions.md](../../docs/transitions.md).
