package recurrent

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// The recurrent policies must answer a cue shown a number of steps earlier, which
// a feed-forward policy sees only through stacked observations.
func TestRecurrentPPORemembersTheCue(t *testing.T) {
	if testing.Short() {
		t.Skip("trains recurrent policies for up to 400,000 steps")
	}
	cases := []struct {
		name  string
		delay int
		cell  string
		steps int
	}{
		{"gru delay 5", 5, "gru", 150000},
		{"lstm delay 5", 5, "lstm", 150000},
		{"gru delay 30", 30, "gru", 400000},
		{"lstm delay 30", 30, "lstm", 400000},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			e, err := envs.NewDelayedCue(c.delay, nil)
			if err != nil {
				t.Fatal(err)
			}
			res, err := Train(context.Background(), e, Config{TotalSteps: c.steps, Cell: c.cell, Seed: 1})
			if err != nil {
				t.Fatal(err)
			}
			test, _ := envs.NewDelayedCue(c.delay, nil)
			acc, err := Evaluate(test, res.Policy, 500, 77)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("accuracy %.3f", acc)
			if acc < 0.95 {
				t.Fatalf("accuracy %.3f, want at least 0.95", acc)
			}
		})
	}
}
