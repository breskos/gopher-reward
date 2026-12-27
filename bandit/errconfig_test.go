package bandit

import (
	"errors"
	"testing"
)

func TestConfigErrorsMatchErrConfig(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1}
	check := func(name string, err error) {
		if !errors.Is(err, ErrConfig) {
			t.Errorf("%s: %v, want an ErrConfig", name, err)
		}
	}
	_, err := NewEpsilonGreedy(cfg, 2)
	check("epsilon", err)
	_, err = NewLinUCB(cfg, -1)
	check("alpha", err)
	_, err = NewThompson(cfg, 0)
	check("scale", err)
	_, err = NewEpsilonGreedy(Config{Dim: 1}, 0.1)
	check("actions", err)
	_, err = NewInterval(IntervalConfig{Low: 1, High: 0})
	check("interval", err)
	_, err = NewSharedLinUCB(SharedConfig{})
	check("shared", err)
	_, err = NewNeuralLinear(NeuralConfig{})
	check("neural", err)
}
