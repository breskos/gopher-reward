package ars

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Train(context.Background(), pendulums(t, 1), Config{Directions: -1}); !errors.Is(err, ErrConfig) {
		t.Errorf("negative Directions gave %v, want an ErrConfig", err)
	}
}
