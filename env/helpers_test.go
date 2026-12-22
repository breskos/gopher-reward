package env_test

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

func mustBox(t *testing.T, low, high []float64) space.Box {
	t.Helper()
	b, err := space.NewBox(low, high)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// fixed reports a fixed observation space and returns a fixed observation.
type fixed struct {
	obs   space.Space
	value []float64
}

func (f *fixed) ObservationSpace() space.Space { return f.obs }
func (f *fixed) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(1)
	return d
}
func (f *fixed) Reset(rng *rand.Rand) ([]float64, error) {
	return append([]float64(nil), f.value...), nil
}
func (f *fixed) Step([]float64) (env.Step, error) { return env.Step{}, env.ErrNotReset }
