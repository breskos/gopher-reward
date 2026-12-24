package usecase

import (
	"context"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/sac"
)

// HVACReport compares SAC with simple heater rules, all judged by simulation on
// the undiscounted return of a 48-hour day.
type HVACReport struct {
	Optimal      Score   // the dynamic-programming plan, measured by simulation
	OptimalExact float64 // its exact value from the start, averaged over the start temperatures
	SAC          Score
	Thermostat   Score // heater on below 21 °C, off otherwise
	Constant     Score // best constant power, chosen on a grid of 0.05 steps
	ConstantU    float64
	Off          Score
	Random       Score
}

// hvacEnv returns a fresh 48-hour environment of the default use case.
func hvacEnv() (env.Env, error) {
	e, err := NewHVACEnv(DefaultHVAC())
	if err != nil {
		return nil, err
	}
	return env.TimeLimit(e, DefaultHVAC().Horizon)
}

// RunHVAC trains SAC on the room for steps environment steps and compares it with
// the heater rules. Every score is the mean over episodes days.
func RunHVAC(seed uint64, steps, episodes int) (HVACReport, error) {
	trainEnv, err := hvacEnv()
	if err != nil {
		return HVACReport{}, err
	}
	evalEnv, err := hvacEnv()
	if err != nil {
		return HVACReport{}, err
	}
	return runHVAC(trainEnv, evalEnv, seed, steps, episodes)
}

// runHVAC trains SAC on trainEnv and evaluates on evalEnv, which must be a
// separate instance so that the evaluation can be tested in isolation.
func runHVAC(trainEnv, evalEnv env.Env, seed uint64, steps, episodes int) (HVACReport, error) {
	h := DefaultHVAC()
	var rep HVACReport
	// SAC learns from rewards scaled by 0.1; the evaluation uses the unscaled environment.
	train, err := env.ScaleReward(trainEnv, 0.1)
	if err != nil {
		return rep, err
	}
	res, err := sac.Train(context.Background(), train, sac.Config{TotalSteps: steps, Seed: seed})
	if err != nil {
		return rep, err
	}
	const gamma = 1.0
	rep.SAC, err = Discounted(evalEnv, sac.Deterministic(res), episodes, h.Horizon, gamma, seed+1)
	if err != nil {
		return rep, err
	}
	plan := SolveHVAC(h)
	rep.Optimal, err = Discounted(evalEnv, func(obs []float64) []float64 {
		return []float64{plan.Power(hourOf(obs, h.Horizon), 20+5*obs[0])}
	}, episodes, h.Horizon, gamma, seed+7)
	if err != nil {
		return rep, err
	}
	nodes, weights := gaussNodes(hvacNoiseN)
	for j, z := range nodes {
		rep.OptimalExact += weights[j] * plan.Value(0, 18+0.5*z)
	}
	rep.Thermostat, err = Discounted(evalEnv, func(obs []float64) []float64 {
		temp := 20 + 5*obs[0]
		if temp < h.Comfort {
			return []float64{1}
		}
		return []float64{0}
	}, episodes, h.Horizon, gamma, seed+2)
	if err != nil {
		return rep, err
	}
	rep.Off, err = Discounted(evalEnv, func([]float64) []float64 { return []float64{0} }, episodes, h.Horizon, gamma, seed+3)
	if err != nil {
		return rep, err
	}
	// Random power, uniform in [0, 1], from a seeded source.
	rng := rand.New(rand.NewPCG(seed+4, 7))
	rep.Random, err = Discounted(evalEnv, func([]float64) []float64 { return []float64{rng.Float64()} }, episodes, h.Horizon, gamma, seed+4)
	if err != nil {
		return rep, err
	}
	bestU, best := 0.0, math.Inf(-1)
	for i := 0; i <= 20; i++ {
		u := float64(i) * 0.05
		s, err := Discounted(evalEnv, func([]float64) []float64 { return []float64{u} }, 200, h.Horizon, gamma, seed+5)
		if err != nil {
			return rep, err
		}
		if s.Mean > best {
			bestU, best = u, s.Mean
		}
	}
	rep.ConstantU = bestU
	rep.Constant, err = Discounted(evalEnv, func([]float64) []float64 { return []float64{bestU} }, episodes, h.Horizon, gamma, seed+6)
	return rep, err
}

// hourOf recovers the hour of the horizon from the observation.
func hourOf(obs []float64, horizon int) int {
	hour := int(math.Round(obs[4] * float64(horizon)))
	return min(max(hour, 0), horizon-1)
}
