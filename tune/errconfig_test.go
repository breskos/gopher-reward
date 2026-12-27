package tune

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Search(context.Background(), toySpace, toy, Config{Trials: -1}); !errors.Is(err, ErrConfig) {
		t.Errorf("negative Trials gave %v, want an ErrConfig", err)
	}
}
