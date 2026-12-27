package pg

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Train(context.Background(), cartPole(t), Config{TotalSteps: 10}); !errors.Is(err, ErrConfig) {
		t.Errorf("a missing Method gave %v, want an ErrConfig", err)
	}
	if _, err := Train(context.Background(), nil, Config{Method: PPO, TotalSteps: 10}); err == nil || errors.Is(err, ErrConfig) {
		t.Errorf("a missing environment gave %v, want an error that is not ErrConfig", err)
	}
}
