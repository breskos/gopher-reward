package rnd

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/pg"
)

// firstGoal records the environment step at which the inner environment first
// paid its reward, 0 while it has not.
type firstGoal struct {
	env.Env
	steps, first int
}

func (f *firstGoal) Step(a []float64) (env.Step, error) {
	st, err := f.Env.Step(a)
	f.steps++
	if err == nil && st.Reward > 0 && f.first == 0 {
		f.first = f.steps
	}
	return st, err
}

// gridRun is one seed of the RND gate: whether the greedy policy reaches the
// goal after training, and the training step at which the goal was first
// found (budget+1 when never).
type gridRun struct{ goal, first float64 }

// sparseGridRuns trains PPO for 200,000 steps on the 20×20 sparse grid
// (episodes of 200 steps) on every seed, with the bonus when cfg is not nil.
func sparseGridRuns(seeds []uint64, cfg *Config) ([]gridRun, error) {
	const budget = 200_000
	return gate.Run(seeds, func(seed uint64) (gridRun, error) {
		g, err := envs.NewSparseGrid(20, 200)
		if err != nil {
			return gridRun{}, err
		}
		inner := &firstGoal{Env: g}
		var e env.Env = inner
		if cfg != nil {
			c := *cfg
			c.Seed = seed
			b, err := New(2, c)
			if err != nil {
				return gridRun{}, err
			}
			if e, err = Wrap(inner, b); err != nil {
				return gridRun{}, err
			}
		}
		res, err := pg.Train(context.Background(), e, pg.Config{Method: pg.PPO, TotalSteps: budget, Seed: seed}, nil)
		if err != nil {
			return gridRun{}, err
		}
		test, err := envs.NewSparseGrid(20, 200)
		if err != nil {
			return gridRun{}, err
		}
		sum, err := eval.Run(context.Background(), test, pg.Greedy(res.Actor), eval.Config{Episodes: 1, Seed: 1001})
		if err != nil {
			return gridRun{}, err
		}
		first := float64(inner.first)
		if inner.first == 0 {
			first = budget + 1
		}
		return gridRun{sum.MeanReturn, first}, nil
	})
}

func pick(rs []gridRun, f func(gridRun) float64) []float64 {
	v := make([]float64, len(rs))
	for i, r := range rs {
		v[i] = f(r)
	}
	return v
}

// TestRNDGate is version 2 of the gate of v0.36, declared before its run under
// method 2 of docs/gates.md, on the seeds 111 to 120. PPO (defaults, 200,000
// steps) learns the 20×20 sparse grid with the bonus (Coef 1, DecaySteps
// 100,000, the other defaults) and without it. Two clauses:
//
//   - the greedy policy after training reaches the goal on at least 70 % of the
//     seeds with the bonus (score 1 or 0, IQM at least 0.5);
//   - the bonus finds the goal sooner: the probability that a run with the
//     bonus first reaches the goal during training at an earlier step than a
//     run without it (a run that never does counts as 200,001) has a lower end
//     above 0.5.
//
// Version 1 (seeds 101 to 110, a constant Coef) met its first clause (8 of 10)
// and missed the second, the probability that the bonus raises the final
// score: 0.70 [0.50, 0.90]. Two things were found on the development seeds 21
// to 40. With a constant bonus every run found the goal during training (20 of
// 20, without the bonus 9 of 20), but the greedy policy went there on only 12:
// the bonus is positive at every step, and an episode that ends at the goal
// loses the bonuses it would still collect. With DecaySteps 100,000 it went
// there on 16. And a score of 0 or 1 on ten seeds cannot show a difference of
// that size: even 8 of 10 against 4 of 10 gives a lower end of 0.50. The
// second clause therefore measures what the bonus is for, finding the goal,
// on a scale with more than two values.
func TestRNDGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	with, err := sparseGridRuns(gate.NextSeeds, &Config{DecaySteps: 100_000})
	if err != nil {
		t.Fatal(err)
	}
	without, err := sparseGridRuns(gate.NextSeeds, nil)
	if err != nil {
		t.Fatal(err)
	}
	goal := func(r gridRun) float64 { return r.goal }
	first := func(r gridRun) float64 { return r.first }
	t.Logf("seeds %v: goal reached with the bonus %v, without %v", gate.NextSeeds, pick(with, goal), pick(without, goal))
	t.Logf("first goal during training with the bonus %v, without %v", pick(with, first), pick(without, first))
	r, err := gate.Judge(gate.NextSeeds, pick(with, goal), gate.Criterion{Name: "goal reached by PPO with the bonus", Threshold: 0.5})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
	// Fewer steps is better: compare the negated steps.
	neg := func(v []float64) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = -x
		}
		return out
	}
	iv, err := gate.Improvement(neg(pick(with, first)), neg(pick(without, first)))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that the bonus finds the goal sooner: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("the bonus is not shown to find the goal sooner: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
