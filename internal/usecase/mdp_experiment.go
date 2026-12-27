package usecase

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/env"
)

// Score is a mean with its standard error.
type Score struct {
	Mean, StdErr float64
}

// Discounted plays policy in e for episodes episodes of horizon steps, starting
// from the state e resets to, and returns the mean and standard error of the
// discounted return. The random source is seeded, so the same seed gives the same score.
func Discounted(e env.Env, policy func(obs []float64) []float64, episodes, horizon int, gamma float64, seed uint64) (Score, error) {
	if episodes < 1 || horizon < 1 {
		return Score{}, fmt.Errorf("usecase: evaluation needs at least one episode and one step, got %d episodes and horizon %d", episodes, horizon)
	}
	rng := rand.New(rand.NewPCG(seed, 99))
	var sum, sumSq float64
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			return Score{}, err
		}
		ret, disc := 0.0, 1.0
		for range horizon {
			st, err := e.Step(policy(obs))
			if err != nil {
				return Score{}, err
			}
			ret += disc * st.Reward
			disc *= gamma
			obs = st.Observation
		}
		sum += ret
		sumSq += ret * ret
	}
	n := float64(episodes)
	mean := sum / n
	variance := math.Max(sumSq/n-mean*mean, 0)
	return Score{Mean: mean, StdErr: math.Sqrt(variance / n)}, nil
}

// MDPReport compares the learned policy of a finite MDP use case with the exact
// optimum, the best threshold-type policy and a random policy, all from the
// start state.
type MDPReport struct {
	Start         int
	Optimal       float64 // exact value of the start state
	Baseline      Score   // best fixed policy of the family, measured by simulation
	BaselineK     int     // its parameter
	BaselineExact float64 // exact value of that policy from the start state, to check the simulation
	Learned       Score   // DQN, measured by simulation
	Random        Score
	TrainSteps    int
}

// mdpEnv returns a fresh environment of an MDP use case, with the reward
// scaled by 0.1 so that the Q-values stay in a range the network learns well,
// and episodes cut at 200 steps. Training and the checks of KeepBest each get
// their own instance.
type mdpEnv func() (env.Env, error)

func scaledTimed(make func() (env.Env, error)) mdpEnv {
	return func() (env.Env, error) {
		e, err := make()
		if err != nil {
			return nil, err
		}
		scaled, err := env.ScaleReward(e, 0.1)
		if err != nil {
			return nil, err
		}
		return env.TimeLimit(scaled, 200)
	}
}

// trainMDP trains DQN with the best checkpoint judged on separate episodes.
func trainMDP(mk mdpEnv, gamma float64, steps int, seed uint64) (*dqn.Result, error) {
	train, err := mk()
	if err != nil {
		return nil, err
	}
	return dqn.Train(context.Background(), train, dqn.Config{
		TotalSteps:    steps,
		Gamma:         gamma,
		Hidden:        []int{32, 32},
		LearningRate:  1e-3,
		Double:        true,
		Tau:           0.01,
		EpsilonSteps:  steps / 6,
		KeepBest:      true,
		CheckEvery:    steps / 12,
		CheckEpisodes: 20,
		CheckEnv: func() env.Env {
			c, err := mk()
			if err != nil {
				panic(err) // mk succeeded for train, so it succeeds here
			}
			return c
		},
		Seed: seed,
	})
}

// randomIn returns a policy that chooses uniformly among the first n actions,
// from its own seeded random source, so that the score is reproducible.
func randomIn(n int, seed uint64) func([]float64) []float64 {
	rng := rand.New(rand.NewPCG(seed, 7))
	return func([]float64) []float64 { return []float64{float64(rng.IntN(n))} }
}

// RunInventory trains DQN on the inventory use case and compares it with the
// exact optimum and the best base-stock policy. Scores are in the units of the
// environment (costs are negative rewards).
func RunInventory(seed uint64, steps, episodes int) (MDPReport, error) {
	in := DefaultInventory()
	mk := func() (env.Env, error) { return NewInventoryEnv(in) }
	return runInventory(in, mk, mk, seed, steps, episodes)
}

// runInventory trains on trainMk and evaluates on evalMk, a separate instance.
func runInventory(in Inventory, trainMk, evalMk func() (env.Env, error), seed uint64, steps, episodes int) (MDPReport, error) {
	values, _, err := in.Solve()
	if err != nil {
		return MDPReport{}, err
	}
	start := InventoryStart
	rep := MDPReport{Start: start, Optimal: values[start], TrainSteps: steps}

	e, err := evalMk()
	if err != nil {
		return rep, err
	}
	res, err := trainMDP(scaledTimed(trainMk), in.Gamma, steps, seed)
	if err != nil {
		return rep, err
	}
	// Evaluation uses the unscaled environment, with the discounted return of the model.
	rep.Learned, err = Discounted(e, dqn.Greedy(res.Q), episodes, 200, in.Gamma, seed+1)
	if err != nil {
		return rep, err
	}
	rep.Random, err = Discounted(e, randomIn(in.MaxOrder+1, seed+2), episodes, 200, in.Gamma, seed+2)
	if err != nil {
		return rep, err
	}
	// The best base-stock level, chosen on the exact values, is then measured by simulation.
	bestLevel, bestValue := 0, math.Inf(-1)
	for level := 0; level <= in.Max; level++ {
		pol, err := EvaluatePolicy(in.Max+1, in.Model(), in.Gamma, in.BaseStock(level))
		if err != nil {
			return rep, err
		}
		if pol[start] > bestValue {
			bestLevel, bestValue = level, pol[start]
		}
	}
	rep.BaselineK, rep.BaselineExact = bestLevel, bestValue
	base := in.BaseStock(bestLevel)
	rep.Baseline, err = Discounted(e, func(obs []float64) []float64 {
		return []float64{float64(base[int(math.Round(obs[0]*float64(in.Max)))])}
	}, episodes, 200, in.Gamma, seed+3)
	return rep, err
}

// RunMaintenance trains DQN on the maintenance use case and compares it with the
// exact optimum and the best threshold policy.
func RunMaintenance(seed uint64, steps, episodes int) (MDPReport, error) {
	m := DefaultMaintenance()
	mk := func() (env.Env, error) { return NewMaintenanceEnv(m) }
	return runMaintenance(m, mk, mk, seed, steps, episodes)
}

// runMaintenance trains on trainMk and evaluates on evalMk, a separate instance.
func runMaintenance(m Maintenance, trainMk, evalMk func() (env.Env, error), seed uint64, steps, episodes int) (MDPReport, error) {
	values, _, err := m.Solve()
	if err != nil {
		return MDPReport{}, err
	}
	rep := MDPReport{Start: 0, Optimal: values[0], TrainSteps: steps}
	e, err := evalMk()
	if err != nil {
		return rep, err
	}
	res, err := trainMDP(scaledTimed(trainMk), m.Gamma, steps, seed)
	if err != nil {
		return rep, err
	}
	rep.Learned, err = Discounted(e, dqn.Greedy(res.Q), episodes, 200, m.Gamma, seed+1)
	if err != nil {
		return rep, err
	}
	rep.Random, err = Discounted(e, randomIn(2, seed+2), episodes, 200, m.Gamma, seed+2)
	if err != nil {
		return rep, err
	}
	bestK, bestValue := 0, math.Inf(-1)
	for k := 0; k <= m.Max+1; k++ {
		pol, err := EvaluatePolicy(m.Max+1, m.Model(), m.Gamma, m.Threshold(k))
		if err != nil {
			return rep, err
		}
		if pol[0] > bestValue {
			bestK, bestValue = k, pol[0]
		}
	}
	rep.BaselineK, rep.BaselineExact = bestK, bestValue
	thr := m.Threshold(bestK)
	rep.Baseline, err = Discounted(e, func(obs []float64) []float64 {
		return []float64{float64(thr[int(math.Round(obs[0]*float64(m.Max)))])}
	}, episodes, 200, m.Gamma, seed+3)
	if err != nil {
		return rep, fmt.Errorf("maintenance baseline: %w", err)
	}
	return rep, nil
}
