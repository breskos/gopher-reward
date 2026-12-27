package dqn

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	bad := Config{TotalSteps: 10, CheckpointEvery: -1}
	if _, err := Train(context.Background(), mustCart(t), bad); !errors.Is(err, ErrConfig) {
		t.Errorf("Train: %v, want an ErrConfig", err)
	}
	if _, err := TrainBranching(context.Background(), dials(t), bad); !errors.Is(err, ErrConfig) {
		t.Errorf("TrainBranching: %v, want an ErrConfig", err)
	}
}
