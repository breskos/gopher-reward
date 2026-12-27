package gail

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	cfg := Config{Policy: shortPolicy(), DiscriminatorRate: -1}
	if _, err := Train(context.Background(), pendulum(t), demonstrations(4), cfg); !errors.Is(err, ErrConfig) {
		t.Errorf("a negative DiscriminatorRate gave %v, want an ErrConfig", err)
	}
}
