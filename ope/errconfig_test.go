package ope

import (
	"context"
	"errors"
	"math/rand/v2"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(10, 10)), 2, 0)
	if _, err := FQE(context.Background(), data, targetProbs, FQEConfig{Gamma: 2}); !errors.Is(err, ErrConfig) {
		t.Errorf("Gamma 2 gave %v, want an ErrConfig", err)
	}
}
