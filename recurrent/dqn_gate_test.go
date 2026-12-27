package recurrent

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// TestRecurrentDQNGate is the gate of v0.35, declared before the run under
// method 2 of docs/gates.md. On envs.DelayedCue with delay 30 (31 steps an
// episode, the cue only at the first) recurrent DQN (GRU, the defaults:
// windows of 40 with a burn-in of 20, value rescaling) and feed-forward DQN
// (package dqn, the defaults, no stacked observations) train for 100,000
// steps on each confirmation seed. The score is the share of correct answers
// of the greedy policy over 500 episodes. The gate has two clauses: recurrent
// DQN has an IQM of 1.0 with at least 70 % of the seeds at 1.0; feed-forward
// DQN stays at chance, an IQM of at most 0.6 with at least 70 % of the seeds
// at most 0.6. On the development seeds 1 to 3 recurrent DQN reached 1.000
// after 100,000 and after 300,000 steps, feed-forward DQN 0.516.
func TestRecurrentDQNGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty networks, run without -short")
	}
	rec, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewDelayedCue(30, nil)
		if err != nil {
			return 0, err
		}
		res, err := TrainDQN(context.Background(), e, DQNConfig{TotalSteps: 100_000, Seed: seed})
		if err != nil {
			return 0, err
		}
		test, err := envs.NewDelayedCue(30, nil)
		if err != nil {
			return 0, err
		}
		return Evaluate(test, res.Policy, 500, 1001)
	})
	if err != nil {
		t.Fatal(err)
	}
	ff, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		e, err := envs.NewDelayedCue(30, nil)
		if err != nil {
			return 0, err
		}
		res, err := dqn.Train(context.Background(), e, dqn.Config{TotalSteps: 100_000, Seed: seed})
		if err != nil {
			return 0, err
		}
		test, err := envs.NewDelayedCue(30, nil)
		if err != nil {
			return 0, err
		}
		sum, err := eval.Run(context.Background(), test, dqn.Greedy(res.Q), eval.Config{Episodes: 500, Seed: 1001})
		return sum.MeanReturn, err
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		scores []float64
		crit   gate.Criterion
	}{
		{rec, gate.Criterion{Name: "recurrent DQN accuracy on the delayed cue, delay 30", Threshold: 1}},
		{ff, gate.Criterion{Name: "feed-forward DQN accuracy on the delayed cue, delay 30", Threshold: 0.6, AtMost: true}},
	} {
		r, err := gate.Judge(gate.ConfirmSeeds, c.scores, c.crit)
		if err != nil {
			t.Fatal(err)
		}
		gate.Assert(t, r)
	}
}
