package td3

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
)

// A learning rate this large makes the weights overflow within a few updates;
// the training reports the non-finite gradient as an error instead of panicking.
func TestDivergenceIsReportedAsAnError(t *testing.T) {
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	c := tinyTD3()
	c.LearningRate = 1e300
	if _, err := Train(context.Background(), p, c); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("error %v, want a non-finite error", err)
	}
}
