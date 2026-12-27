package her

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/sac"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/td3"
)

// The gates of HER, version 2, declared before the run under method 2 of
// docs/gates.md. Each gate trains with relabelling (4 copies per step) and
// without it on the ten confirmation seeds, and scores the success rate of the
// final policy over 200 episodes with the evaluation seed 1001. It has two
// clauses, each judged by IQM and a share of 70 %: the rate with relabelling
// meets the "solved" threshold, and the rate without it stays below the "not
// solved" one. The settings are those of version 1, chosen on the tuning seeds
// 11 to 13:
//
//   - point goal, offline TD3 on 2,000 random episodes, 20,000 steps:
//     with HER ≥ 0.9, without ≤ 0.495 (below 0.5);
//   - point goal, online TD3 with the hook, 20,000 steps: the same thresholds;
//   - point goal, online SAC with the hook, 20,000 steps: the same thresholds;
//   - 10 × 10 grid goal, DQN with the hook, 5,000 steps: with HER ≥ 0.5,
//     without ≤ 0.295 (below 0.3).
//
// Version 1 asked for the thresholds on three seeds each (1 to 3, 41 to 43 and
// 51 to 53) and was met; its results are in docs/gates.md.
const (
	herCopies   = 4
	herEpisodes = 200
	herEvalSeed = 1001
)

// herRates is the success rate of one seed with and without relabelling.
type herRates struct{ with, without float64 }

// judgeHER asserts both clauses of a HER gate.
func judgeHER(t *testing.T, name string, runs []herRates, solved, notSolved float64) {
	t.Helper()
	with, without := make([]float64, len(runs)), make([]float64, len(runs))
	for i, r := range runs {
		with[i], without[i] = r.with, r.without
	}
	for _, c := range []struct {
		scores []float64
		crit   gate.Criterion
	}{
		{with, gate.Criterion{Name: name + ", success with HER", Threshold: solved}},
		{without, gate.Criterion{Name: name + ", success without HER", Threshold: notSolved, AtMost: true}},
	} {
		r, err := gate.Judge(gate.ConfirmSeeds, c.scores, c.crit)
		if err != nil {
			t.Fatal(err)
		}
		gate.Assert(t, r)
	}
}

func TestHERSolvesThePointGoalOnlyWithRelabelling(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	ctx := context.Background()
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (herRates, error) {
		e, err := envs.NewPointGoal()
		if err != nil {
			return herRates{}, err
		}
		eps, err := Collect(ctx, e, nil, 2000, seed)
		if err != nil {
			return herRates{}, err
		}
		box := e.ActionSpace().(space.Box)
		rate := map[int]float64{}
		for _, k := range []int{0, herCopies} {
			data, err := Relabel(eps, e, k, seed)
			if err != nil {
				return herRates{}, err
			}
			res, err := td3.TrainOffline(ctx, data, box, td3.Config{TotalSteps: 20000, Seed: seed})
			if err != nil {
				return herRates{}, err
			}
			if rate[k], err = Success(ctx, e, td3.Deterministic(res), herEpisodes, herEvalSeed); err != nil {
				return herRates{}, err
			}
		}
		return herRates{with: rate[herCopies], without: rate[0]}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	judgeHER(t, "offline TD3 on the point goal", runs, 0.9, 0.495)
}

// onlineRates trains with and without the hook through train and scores the
// returned policy on a fresh point goal.
func onlineRates(seed uint64, train func(e envs.GoalEnv, hook bool) (func([]float64) []float64, error)) (herRates, error) {
	rate := map[bool]float64{}
	for _, hook := range []bool{false, true} {
		e, err := envs.NewPointGoal()
		if err != nil {
			return herRates{}, err
		}
		policy, err := train(e, hook)
		if err != nil {
			return herRates{}, err
		}
		ev, err := envs.NewPointGoal()
		if err != nil {
			return herRates{}, err
		}
		if rate[hook], err = Success(context.Background(), ev, policy, herEpisodes, herEvalSeed); err != nil {
			return herRates{}, err
		}
	}
	return herRates{with: rate[true], without: rate[false]}, nil
}

func TestHERSolvesThePointGoalOnlineWithTheHook(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (herRates, error) {
		return onlineRates(seed, func(e envs.GoalEnv, hook bool) (func([]float64) []float64, error) {
			cfg := td3.Config{TotalSteps: 20000, Seed: seed}
			if hook {
				var err error
				if cfg.Relabel, err = Hook(e, herCopies, seed); err != nil {
					return nil, err
				}
			}
			res, err := td3.Train(context.Background(), e, cfg)
			if err != nil {
				return nil, err
			}
			return td3.Deterministic(res), nil
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	judgeHER(t, "online TD3 on the point goal", runs, 0.9, 0.495)
}

func TestHERSolvesThePointGoalOnlineWithSAC(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (herRates, error) {
		return onlineRates(seed, func(e envs.GoalEnv, hook bool) (func([]float64) []float64, error) {
			cfg := sac.Config{TotalSteps: 20000, Seed: seed}
			if hook {
				var err error
				if cfg.Relabel, err = Hook(e, herCopies, seed); err != nil {
					return nil, err
				}
			}
			res, err := sac.Train(context.Background(), e, cfg)
			if err != nil {
				return nil, err
			}
			return sac.Deterministic(res), nil
		})
	})
	if err != nil {
		t.Fatal(err)
	}
	judgeHER(t, "online SAC on the point goal", runs, 0.9, 0.495)
}

func TestHERSolvesTheGridGoalWithDQNAndTheHook(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	ctx := context.Background()
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (herRates, error) {
		rate := map[int]float64{}
		for _, k := range []int{0, herCopies} {
			e, err := envs.NewGridGoal(10)
			if err != nil {
				return herRates{}, err
			}
			cfg := dqn.Config{TotalSteps: 5000, Warmup: 1000, BatchSize: 64, Hidden: []int{64, 64}, LearningRate: 1e-3, Seed: seed}
			if k > 0 {
				if cfg.Relabel, err = Hook(e, k, seed); err != nil {
					return herRates{}, err
				}
			}
			res, err := dqn.Train(ctx, e, cfg)
			if err != nil {
				return herRates{}, err
			}
			ev, err := envs.NewGridGoal(10)
			if err != nil {
				return herRates{}, err
			}
			if rate[k], err = Success(ctx, ev, dqn.Greedy(res.Q), herEpisodes, herEvalSeed); err != nil {
				return herRates{}, err
			}
		}
		return herRates{with: rate[herCopies], without: rate[0]}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	judgeHER(t, "DQN on the grid goal", runs, 0.5, 0.295)
}
