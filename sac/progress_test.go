package sac

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func checkEpisodes(t *testing.T, name string, got []Episode, returns []float64, steps int) {
	t.Helper()
	if len(got) == 0 || len(got) != len(returns) {
		t.Fatalf("%s: %d episodes reported, %d finished", name, len(got), len(returns))
	}
	last := 0
	for i, ep := range got {
		if ep.Index != i+1 || ep.Return != returns[i] || ep.Steps <= last || ep.Steps > steps {
			t.Fatalf("%s: episode %d reported as %+v, return %v, after step %d of %d", name, i, ep, returns[i], last, steps)
		}
		last = ep.Steps
	}
}

func TestProgressReportsEveryEpisode(t *testing.T) {
	var got []Episode
	res, err := Train(context.Background(), pendulum(t), Config{TotalSteps: 450, BatchSize: 32, Hidden: []int{8}, Seed: 1, Progress: func(ep Episode) { got = append(got, ep) }})
	if err != nil {
		t.Fatal(err)
	}
	checkEpisodes(t, "sac", got, res.Returns, res.Steps)

	cart, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	got = nil
	dr, err := TrainDiscrete(context.Background(), cart, DiscreteConfig{TotalSteps: 300, BatchSize: 32, Seed: 1, Progress: func(ep Episode) { got = append(got, ep) }})
	if err != nil {
		t.Fatal(err)
	}
	checkEpisodes(t, "discrete sac", got, dr.Returns, dr.Steps)
}
