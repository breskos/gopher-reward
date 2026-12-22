# Reward shaping

A reward function for a chain of six states, where the goal pays only at the end, built from tested parts:

- a weighted sum of a goal bonus, a cost for every step and a penalty for moving left, whose terms are printed with `Breakdown`,
- potential-based shaping with the distance to the goal, which gives an immediate signal without changing which action is best,
- clipping of the shaped reward to `[-2, 2]`.

The example shows how to:

- build a `reward.Sum` and read its terms,
- use `reward.NewForbid` for a penalty and `reward.NewShaping` for shaping,
- pass a reward to an environment and run the best policy on it.

```
go run .
```

Expected output:

```
step 0 -> 1 (right), terms map[goal:0 left:0 step:-0.01], total -0.01
  shaped and clipped: 0.180
step 1 -> 0 (left), terms map[goal:0 left:-0.05 step:-0.01], total -0.06
  shaped and clipped: -0.260
best policy reaches the goal in 5 steps, shaped return 2.660
```

See [docs/rewards.md](../../docs/rewards.md).
