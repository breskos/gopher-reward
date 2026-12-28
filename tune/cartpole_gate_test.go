package tune

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
)

// cartPoleSteps is the budget of the tuned cart-pole configuration: a quarter
// of the 80,000 steps of the DQN gate.
const cartPoleSteps = 20_000

// tunedCartPole is the DQN configuration for cart-pole at 20,000 steps. It was
// found in two stages. Search (TPE, 48 trials, six in parallel, seed 2) ran over
// LearningRate log-uniform in [1e-4, 1e-2], BatchSize in {32, 64, 128}, Warmup
// in [200, 2000], TargetEvery in [100, 2000], EpsilonSteps in [1000, 10000],
// Double and Tau in {0, 0.005, 0.01, 0.02}; the objective was the greedy return
// over 20 episodes after 20,000 steps, averaged over the development seeds 11
// to 14. The best eight trials all scored 466 to 500 there, but a single run at
// this budget depends on the smallest change: the best trial, with its learning
// rate rounded to four digits, scored 117 to 254 on its own seeds. So the eight
// were scored again as written here, rounded, on the development seeds 1 to 8,
// and this one, the second of the search (498.7), had the highest mean: 413.6,
// against 142.8 for the default. TargetEvery is left out: it is ignored with Tau.
// A first search with two seeds per trial (1 and 2) found a configuration that
// did not hold on the seeds 3 to 8 (116 against 137 for the default).
var tunedCartPole = dqn.Config{
	LearningRate: 0.002929,
	BatchSize:    32,
	Warmup:       392,
	EpsilonSteps: 5704,
	Double:       true,
	Tau:          0.01,
}

// TestTunedCartPoleGate is the gate of the tuned cart-pole configuration
// (v0.40), declared before the run under method 2 of docs/gates.md. DQN with the
// default configuration and with tunedCartPole trains for 20,000 steps on
// cart-pole on each confirmation seed; the score is the greedy return over 50
// episodes (evaluation seed 1001). The gate passes when the probability that a
// tuned run returns more than a default run has a 95 % bootstrap interval whose
// lower end is above 0.5. Both sets of scores and their IQMs are reported.
//
// Result of the declared run: met, probability 0.90 [0.70, 1.00]. Tuned: IQM
// 466 [350, 500], seven seeds at 499 or 500, 106 = 297, 109 = 276, 107 = 62.9;
// default: IQM 142 [132, 161], every seed between 122 and 187.
func TestTunedCartPoleGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	scores := func(cfg dqn.Config) ([]float64, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
			e, err := envs.NewCartPole(nil)
			if err != nil {
				return 0, err
			}
			run := cfg
			run.TotalSteps, run.Seed = cartPoleSteps, seed
			res, err := dqn.Train(context.Background(), e, run)
			if err != nil {
				return 0, err
			}
			sum, err := eval.Run(context.Background(), e, res.Policy(), eval.Config{Episodes: 50, Seed: 1001})
			return sum.MeanReturn, err
		})
	}
	def, err := scores(dqn.Config{})
	if err != nil {
		t.Fatal(err)
	}
	tuned, err := scores(tunedCartPole)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []struct {
		name   string
		scores []float64
	}{{"default", def}, {"tuned", tuned}} {
		r, err := gate.Judge(gate.ConfirmSeeds, s.scores, gate.Criterion{Name: s.name + " greedy return after 20,000 steps (reported, no threshold)", Threshold: 0})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%v", r)
	}
	iv, err := gate.Improvement(tuned, def)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that the tuned configuration returns more: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("the tuned configuration is not shown better: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
