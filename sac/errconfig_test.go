package sac

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Train(context.Background(), pendulum(t), Config{TotalSteps: 10, CheckpointEvery: -1}); !errors.Is(err, ErrConfig) {
		t.Errorf("Train: %v, want an ErrConfig", err)
	}
	cart, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := TrainDiscrete(context.Background(), cart, DiscreteConfig{}); !errors.Is(err, ErrConfig) {
		t.Errorf("TrainDiscrete: %v, want an ErrConfig", err)
	}
}
