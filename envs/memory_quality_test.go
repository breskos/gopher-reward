package envs

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/eval"
)

// A feed-forward DQN on the delayed cue with delay 5 is right half the time
// with a stack shorter than the delay, and always right with a stack of delay+1.
func TestStackedDQNNeedsAStackAsLongAsTheDelay(t *testing.T) {
	if testing.Short() {
		t.Skip("trains DQN for 30,000 steps per stack")
	}
	accuracy := func(k int) float64 {
		mk := func() env.Env {
			d, _ := NewDelayedCue(5, nil)
			if k == 1 {
				return d
			}
			s, err := env.Stack(d, k)
			if err != nil {
				t.Fatal(err)
			}
			return s
		}
		res, err := dqn.Train(context.Background(), mk(), dqn.Config{TotalSteps: 30000, Seed: 1, Double: true, TargetTau: 0.01, LearningRate: 1e-3, Hidden: []int{32, 32}})
		if err != nil {
			t.Fatal(err)
		}
		sum, err := eval.Run(context.Background(), mk(), dqn.Greedy(res.Q), eval.Config{Episodes: 500, Seed: 77})
		if err != nil {
			t.Fatal(err)
		}
		return sum.MeanReturn
	}
	if got := accuracy(4); got > 0.6 {
		t.Fatalf("stack 4 answers %.3f right, want about half: the cue is out of its window", got)
	}
	if got := accuracy(6); got < 0.95 {
		t.Fatalf("stack 6 answers %.3f right, want at least 0.95", got)
	}
}
