# Structured spaces

The spaces describe the observations and the actions of an environment. Version 0.1 has `Discrete` (one choice out of n) and `Box` (a bounded continuous vector). Services often have more: several decisions at once, a mix of numbers and categories, flags. The spaces of this guide describe them. They implement the same `space.Space` interface, so environments and algorithms accept them where the interface is used.

Package: `github.com/breskos/gopher-reward/space`.

![Structured spaces](img/spaces.svg)

## The spaces

| Space | Value | `Dim` | `Width` (what a network sees) |
| --- | --- | --- | --- |
| `NewMultiDiscrete(sizes...)` | one integer per dimension, the i-th in `[0, sizes[i])` | number of dimensions | sum of the sizes: one one-hot block per dimension |
| `NewMultiBinary(n)` | `n` values, each 0 or 1 | `n` | `n` |
| `NewDict(parts...)` | the values of the named parts, concatenated in the order given | sum of the parts' `Dim` | sum of the parts' `Width` |
| `NewTuple(parts...)` | the values of the parts, concatenated in order | sum of the parts' `Dim` | sum of the parts' `Width` |

`Dict` and `Tuple` nest: a part can be any space, including another `Dict` or `Tuple`.

## Example

```go
size, _ := space.NewMultiDiscrete(4, 3) // shelf 0 to 3, quantity class 0 to 2
flags, _ := space.NewMultiBinary(2)      // express, insured
obs, _ := space.NewDict(
	space.Named{Name: "load", Space: loadBox},  // a Box with 3 elements
	space.Named{Name: "zone", Space: zoneDiscrete}, // one of 5 zones
)
actions, _ := space.NewTuple(size, flags)

x := []float64{1, 0, 1, 1} // a value of actions: shelf 1, class 0, both flags
ok := actions.Contains(x)  // true
enc, _ := actions.Encode(x) // [0 1 0 0  1 0 0  1 1]
```

The encoding of `actions` for the value above is the one-hot block of the shelf `[0 1 0 0]`, the one-hot block of the class `[1 0 0]`, and then the two flags `[1 1]`: `[0 1 0 0 1 0 0 1 1]`, nine values. The order of the parts is the order of the constructor arguments; `Dict.Part(name)` finds a part and `Dict.Names()` lists them in order.

## What works

- Validation: every constructor returns an error for an empty space, a size below one, a repeated or empty name, or a nil part.
- `Contains` checks the length and every part; `MultiDiscrete` and `MultiBinary` reject non-integers and values outside their range.
- `Sample` draws every part; the sample is always contained in the space.
- `Encode` returns the network's view and an error wrapping `space.ErrNotInSpace` for a value outside the space.
- `Sizes()`, `Names()` and `Part()` return copies; changing them does not change the space.

## What does not work yet

- Two learners train on `MultiDiscrete` actions: branching DQN (`dqn.TrainBranching`, see [branching](branching.md)) and the policy gradients PPO, A2C and TRPO (`pg.Train` with one softmax per dimension, see [policy gradients](policy-gradients.md#multi-discrete-actions)). The other learners refuse a `MultiDiscrete` action with an error.
- Observations of these spaces reach the algorithms as the flat vector of the space; a `Dict` observation is not split into several networks.

## Compatibility

The interface `space.Space` did not change: the new spaces implement its existing methods. Code that used `Discrete` and `Box` is not affected.
