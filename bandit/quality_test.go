package bandit

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// simulation plays a learner against a contextual bandit with a linear reward
// and reports the mean expected regret per round over the last window rounds.
type simulation struct {
	weights [][]float64
	noise   float64
	rounds  int
	window  int
	seed    uint64
}

func (s simulation) run(t *testing.T, learner Learner) float64 {
	t.Helper()
	env, err := envs.NewContextualBandit(s.weights, s.noise, nil)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(s.seed, 99))
	var regret float64
	for round := range s.rounds {
		obs, err := env.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		c, err := learner.Act(obs)
		if err != nil {
			t.Fatal(err)
		}
		st, err := env.Step([]float64{float64(c.Action)})
		if err != nil {
			t.Fatal(err)
		}
		if err := learner.Update(obs, c.Action, st.Reward); err != nil {
			t.Fatal(err)
		}
		if round >= s.rounds-s.window {
			best, _ := env.BestAction(obs)
			regret += expected(s.weights, obs, best) - expected(s.weights, obs, c.Action)
		}
	}
	return regret / float64(s.window)
}

func expected(w [][]float64, x []float64, a int) float64 {
	v := 0.0
	for i := range x {
		v += w[a][i] * x[i]
	}
	return v
}

// weights of four actions over three features: no action is best everywhere.
var qualityWeights = [][]float64{
	{1.0, 0.0, 0.2},
	{0.0, 1.0, -0.2},
	{-0.5, -0.5, 0.6},
	{0.4, 0.4, 0.0},
}

func TestLearnersBeatRandomAndApproachOracle(t *testing.T) {
	if testing.Short() {
		t.Skip("quality test: trains and simulates, run without -short")
	}
	const rounds, window = 4000, 1000
	sim := simulation{weights: qualityWeights, noise: 0.1, rounds: rounds, window: window, seed: 21}
	cfg := Config{Actions: 4, Dim: 3, Seed: 3}

	eg, _ := NewEpsilonGreedy(cfg, 0.1)
	ucb, _ := NewLinUCB(cfg, 0.5)
	ts, _ := NewThompson(cfg, 0.5)
	uniform, _ := NewEpsilonGreedy(cfg, 1)

	regret := map[string]float64{
		"epsilon-greedy": sim.run(t, eg),
		"linucb":         sim.run(t, ucb),
		"thompson":       sim.run(t, ts),
		"random":         sim.run(t, uniform),
	}
	for name, r := range regret {
		t.Logf("%-15s mean regret over the last %d rounds: %.4f", name, window, r)
	}

	if regret["random"] < 0.2 {
		t.Fatalf("random regret %.3f too small: the problem is not hard enough to test", regret["random"])
	}
	// Epsilon-greedy with ε = 0.1 explores uniformly 10 % of the time, so its
	// regret stays near 0.1 times that of a uniform choice: it neither
	// converges to the best action nor loses track of it.
	if eg := regret["epsilon-greedy"]; eg > 0.12*regret["random"] || eg < 0.02*regret["random"] {
		t.Errorf("epsilon-greedy regret %.3f, want about 0.1 × random (%.3f)", eg, regret["random"])
	}
	for _, name := range []string{"linucb", "thompson"} {
		if regret[name] > 0.02 {
			t.Errorf("%s regret %.3f over the last %d rounds, want at most 0.02", name, regret[name], window)
		}
		if regret[name] >= regret["epsilon-greedy"] {
			t.Errorf("%s (%.3f) should beat epsilon-greedy (%.3f) after %d rounds",
				name, regret[name], regret["epsilon-greedy"], rounds)
		}
	}
}

// TestRegretFallsOverTime checks that a learner gets better as it learns: the
// regret of the last window is below the regret of the first window.
func TestRegretFallsOverTime(t *testing.T) {
	if testing.Short() {
		t.Skip("quality test: trains and simulates, run without -short")
	}
	cfg := Config{Actions: 4, Dim: 3, Seed: 5}
	early := simulation{weights: qualityWeights, noise: 0.1, rounds: 300, window: 300, seed: 8}
	late := simulation{weights: qualityWeights, noise: 0.1, rounds: 3000, window: 300, seed: 8}
	ts1, _ := NewThompson(cfg, 0.5)
	ts2, _ := NewThompson(cfg, 0.5)
	first := early.run(t, ts1)
	last := late.run(t, ts2)
	if last >= first {
		t.Fatalf("regret did not fall: first %.3f, after 3000 rounds %.3f", first, last)
	}
}
