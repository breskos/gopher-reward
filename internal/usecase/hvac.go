package usecase

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// HVAC is a room whose temperature follows the outdoor temperature and a heater.
// The heater power u is in [0, 1] and is set once an hour. Per hour the room
// moves by Leak·(outdoor − temperature) + Gain·u + noise; the reward is
// −(EnergyCost·u + (temperature − Comfort)²) for the temperature after the hour.
// The outdoor temperature follows a daily cycle, 1 °C to 11 °C, peaking at 15:00.
type HVAC struct {
	Horizon    int
	Comfort    float64
	EnergyCost float64
	Leak, Gain float64
	Noise      float64
}

// DefaultHVAC is the use case of gopher-reward-data: 48 hours, comfort 21 °C.
// The heater can warm the room by 3 °C an hour, so comfort needs a real
// schedule: at full power the room would sit above 21 °C only in the afternoon.
func DefaultHVAC() HVAC {
	return HVAC{Horizon: 48, Comfort: 21, EnergyCost: 0.5, Leak: 0.15, Gain: 3, Noise: 0.2}
}

// Outdoor is the outdoor temperature at an hour of the day (0 to 24, cyclic).
func Outdoor(hour float64) float64 {
	return 6 + 5*math.Sin(2*math.Pi*(hour-9)/24)
}

// HVACEnv is the use case as an environment with a continuous action. The
// observation holds the room temperature, the outdoor temperature, the hour of
// the day as a sine and a cosine, and the share of the horizon that has passed.
// The last feature makes the observation Markov: a 48-hour day is not the same
// as the second day of it. Each episode starts at midnight at about 18 °C; a
// TimeLimit wrapper ends it after Horizon hours.
type HVACEnv struct {
	h    HVAC
	rng  *rand.Rand
	temp float64
	hour int
}

// NewHVACEnv returns the environment of h.
func NewHVACEnv(h HVAC) (*HVACEnv, error) {
	if h.Horizon < 1 || h.Leak < 0 || h.Leak > 1 || h.Gain <= 0 || h.Noise < 0 {
		return nil, fmt.Errorf("usecase: invalid hvac %+v; Horizon must be at least 1, Leak in [0, 1], Gain positive and Noise zero or more", h)
	}
	return &HVACEnv{h: h}, nil
}

// ObservationSpace bounds the temperatures to [-10, 10] after scaling, the sine
// and cosine to [-1, 1] and the passed share of the horizon to [0, 1].
func (e *HVACEnv) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{-10, -10, -1, -1, 0}, []float64{10, 10, 1, 1, 1})
	return b
}

// ActionSpace is the heater power in [0, 1].
func (e *HVACEnv) ActionSpace() space.Space {
	b, _ := space.NewBox([]float64{0}, []float64{1})
	return b
}

// Reset starts a day at midnight.
func (e *HVACEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	e.rng = rng
	e.temp = 18 + 0.5*rng.NormFloat64()
	e.hour = 0
	return e.obs(), nil
}

// Step sets the heater power for the next hour.
func (e *HVACEnv) Step(action []float64) (env.Step, error) {
	if e.rng == nil {
		return env.Step{}, env.ErrNotReset
	}
	if len(action) != 1 || math.IsNaN(action[0]) || action[0] < 0 || action[0] > 1 {
		return env.Step{}, fmt.Errorf("%w: heater power %v, want a value in [0, 1]", env.ErrInvalidAction, action)
	}
	u := action[0]
	out := Outdoor(float64(e.hour))
	e.temp += e.h.Leak*(out-e.temp) + e.h.Gain*u + e.h.Noise*e.rng.NormFloat64()
	e.hour++
	reward := -(e.h.EnergyCost*u + (e.temp-e.h.Comfort)*(e.temp-e.h.Comfort))
	return env.Step{Observation: e.obs(), Reward: reward}, nil
}

func (e *HVACEnv) obs() []float64 {
	h := float64(e.hour % 24)
	return []float64{
		(e.temp - 20) / 5,
		(Outdoor(float64(e.hour)) - 6) / 5,
		math.Sin(2 * math.Pi * h / 24),
		math.Cos(2 * math.Pi * h / 24),
		float64(e.hour) / float64(e.h.Horizon),
	}
}
