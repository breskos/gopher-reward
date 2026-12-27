package agent

import (
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := New(Config{Actions: 2, Dim: 1, Epsilon: 2}); !errors.Is(err, ErrConfig) {
		t.Errorf("Epsilon 2 gave %v, want an ErrConfig", err)
	}
}
