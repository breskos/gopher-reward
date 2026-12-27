package td3

import (
	"context"
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	if _, err := Train(context.Background(), tdPendulum(t), Config{}); !errors.Is(err, ErrConfig) {
		t.Errorf("a missing TotalSteps gave %v, want an ErrConfig", err)
	}
}
