package recurrent

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	e, err := envs.NewDelayedCue(2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Train(context.Background(), e, Config{}); !errors.Is(err, ErrConfig) {
		t.Errorf("Train: %v, want an ErrConfig", err)
	}
	if _, err := TrainDQN(context.Background(), e, DQNConfig{}); !errors.Is(err, ErrConfig) {
		t.Errorf("TrainDQN: %v, want an ErrConfig", err)
	}
}
