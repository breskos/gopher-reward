package env

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/space"
)

// TimeLimit wraps e so that an episode is truncated after maxSteps steps. The
// step that reaches the limit reports Truncated, unless it also terminated the
// episode. maxSteps must be at least 1.
func TimeLimit(e Env, maxSteps int) (Env, error) {
	if e == nil {
		return nil, errors.New("env: TimeLimit needs an environment; pass the one to limit")
	}
	if maxSteps < 1 {
		return nil, fmt.Errorf("env: TimeLimit needs maxSteps >= 1, got %d; the episode is truncated after that many steps", maxSteps)
	}
	return &timeLimit{inner: e, max: maxSteps}, nil
}

type timeLimit struct {
	inner Env
	max   int
	steps int
}

func (t *timeLimit) ObservationSpace() space.Space { return t.inner.ObservationSpace() }
func (t *timeLimit) ActionSpace() space.Space      { return t.inner.ActionSpace() }

func (t *timeLimit) Reset(rng *rand.Rand) ([]float64, error) {
	t.steps = 0
	return t.inner.Reset(rng)
}

func (t *timeLimit) Step(action []float64) (Step, error) {
	s, err := t.inner.Step(action)
	if err != nil {
		return s, err
	}
	t.steps++
	if t.steps >= t.max && !s.Terminated {
		s.Truncated = true
	}
	return s, nil
}

// ScaleObservation wraps e so that observations are scaled linearly from the
// bounds of its Box observation space to [-1, 1]. Values outside the bounds are
// clipped to [-1, 1]. An element whose bounds are equal is scaled to 0. The
// observation space of the wrapper is the box [-1, 1]^n. e must have a Box
// observation space.
func ScaleObservation(e Env) (Env, error) {
	if e == nil {
		return nil, errors.New("env: ScaleObservation needs an environment; pass the one whose observations to scale")
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok {
		return nil, fmt.Errorf("env: ScaleObservation needs a Box observation space, got %T; scaling works on vectors", e.ObservationSpace())
	}
	ones := make([]float64, box.Dim())
	minusOnes := make([]float64, box.Dim())
	for i := range ones {
		ones[i] = 1
		minusOnes[i] = -1
	}
	scaled, err := space.NewBox(minusOnes, ones)
	if err != nil {
		return nil, err
	}
	return &scaleObservation{inner: e, from: box, to: scaled}, nil
}

type scaleObservation struct {
	inner Env
	from  space.Box
	to    space.Box
}

func (s *scaleObservation) ObservationSpace() space.Space { return s.to }
func (s *scaleObservation) ActionSpace() space.Space      { return s.inner.ActionSpace() }

func (s *scaleObservation) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := s.inner.Reset(rng)
	if err != nil {
		return nil, err
	}
	return s.scale(obs), nil
}

func (s *scaleObservation) Step(action []float64) (Step, error) {
	st, err := s.inner.Step(action)
	if err != nil {
		return st, err
	}
	st.Observation = s.scale(st.Observation)
	return st, nil
}

func (s *scaleObservation) scale(obs []float64) []float64 {
	low, high := s.from.Low(), s.from.High()
	out := make([]float64, len(obs))
	for i, v := range obs {
		width := high[i] - low[i]
		if width == 0 {
			out[i] = 0
			continue
		}
		out[i] = math.Min(math.Max(2*(v-low[i])/width-1, -1), 1)
	}
	return out
}

// ScaleReward wraps e so that every reward is multiplied by factor. factor must
// be finite and not zero.
func ScaleReward(e Env, factor float64) (Env, error) {
	if e == nil {
		return nil, errors.New("env: ScaleReward needs an environment; pass the one whose rewards to scale")
	}
	if math.IsNaN(factor) || math.IsInf(factor, 0) || factor == 0 {
		return nil, fmt.Errorf("env: ScaleReward needs a finite, non-zero factor, got %v; 0.1 shrinks the rewards tenfold, and a negative factor flips their sign", factor)
	}
	return &scaleReward{inner: e, factor: factor}, nil
}

type scaleReward struct {
	inner  Env
	factor float64
}

func (s *scaleReward) ObservationSpace() space.Space { return s.inner.ObservationSpace() }
func (s *scaleReward) ActionSpace() space.Space      { return s.inner.ActionSpace() }

func (s *scaleReward) Reset(rng *rand.Rand) ([]float64, error) {
	return s.inner.Reset(rng)
}

func (s *scaleReward) Step(action []float64) (Step, error) {
	st, err := s.inner.Step(action)
	st.Reward *= s.factor
	return st, err
}
