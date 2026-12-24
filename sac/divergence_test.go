package sac

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
)

// A learning rate this large makes the weights overflow within a few updates.
// The training then reports the non-finite gradient as an error instead of
// panicking, for the classic, the ensemble and the discrete learners.
func TestDivergenceIsReportedAsAnError(t *testing.T) {
	base := Config{TotalSteps: 600, Warmup: 100, BatchSize: 32, BufferSize: 1000, Hidden: []int{8}, Seed: 1, LearningRate: 1e300}
	cases := map[string]Config{
		"sac":    base,
		"tqc":    func() Config { c := base; c.Critics, c.Quantiles = 2, 5; return c }(),
		"crossq": func() Config { c := base; c.CrossQ = true; return c }(),
	}
	for name, c := range cases {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Train(context.Background(), p, c); !errors.Is(err, nn.ErrNonFinite) {
			t.Errorf("%s: error %v, want a non-finite error", name, err)
		}
	}

	cart, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	dc := DiscreteConfig{TotalSteps: 600, Warmup: 100, BatchSize: 32, BufferSize: 1000, Hidden: []int{8}, Seed: 1, LearningRate: 1e300}
	if _, err := TrainDiscrete(context.Background(), cart, dc); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("discrete: error %v, want a non-finite error", err)
	}
}
