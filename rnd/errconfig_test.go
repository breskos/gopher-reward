package rnd

import (
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := New(2, Config{Features: -1}); !errors.Is(err, ErrConfig) {
		t.Errorf("negative Features gave %v, want an ErrConfig", err)
	}
}
