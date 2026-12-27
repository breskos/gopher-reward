package async

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Train(context.Background(), cartPole, Config{}); !errors.Is(err, ErrConfig) {
		t.Errorf("a missing TotalSteps gave %v, want an ErrConfig", err)
	}
}
