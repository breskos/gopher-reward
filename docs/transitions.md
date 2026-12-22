# Transitions

A `transition.Transition` is one step of an agent: state, action, reward, next state, whether the episode ended and the probability of the action under the policy that chose it.

```go
type Transition struct {
	State       []float64
	Action      []float64
	Reward      float64
	NextState   []float64
	Done        bool
	Probability float64 // in (0, 1]; a deterministic policy records 1
}
```

The probability is what off-policy evaluation needs (v0.2): it judges a new policy on the data an old one collected.

## Log

A `transition.Log` keeps the most recent transitions in bounded memory. It is safe for concurrent use: many goroutines append while another one samples batches for training.

```go
log, err := transition.NewLog(10000) // keeps the last 10000 transitions
if err != nil {
	return err
}
if err := log.Append(t); err != nil { // validates t and copies it
	return err
}
batch, err := log.Sample(rng, 32) // uniformly, with replacement
snapshot := log.Snapshot()        // copy, oldest first
```

`Append` rejects non-finite values, probabilities outside `(0, 1]`, a next state of another length than the state and transitions whose state or action length differs from the first one. A rejected transition leaves the log unchanged.

## Saving and loading

`Encode` and `Decode` write and read the log as versioned JSON (`version: 1`). `Save` and `Load` do the same for a file. `Save` writes to a temporary file first and renames it, so a crash never leaves a half-written log.

`Decode` refuses unknown fields, other versions, capacities below 1, more transitions than the capacity and every invalid transition. It has a fuzz test that checks it never panics and that every log it accepts encodes back to an equal one:

```bash
go test -run='^$' -fuzz=FuzzDecode -fuzztime=30s ./transition
```

`Decode` does not allocate the capacity up front: the buffer grows with the transitions it actually reads, so a file that claims a huge capacity cannot exhaust memory.
