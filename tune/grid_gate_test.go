package tune

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/dqn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/her"
	"github.com/breskos/gopher-reward/internal/gate"
)

// gridSteps, gridEpisodes and gridEvalSeed are the budget and the evaluation
// of DQN with hindsight relabelling on the 10 × 10 grid goal, as in the gate
// of package her.
const (
	gridSteps    = 5000
	gridEpisodes = 200
	gridEvalSeed = 1001
)

// gridDefault is the configuration of the grid-goal gate of package her, with
// four relabelled copies per step.
var gridDefault = dqn.Config{Warmup: 1000, BatchSize: 64, Hidden: []int{64, 64}, LearningRate: 1e-3}

const gridDefaultCopies = 4

// tunedGrid and tunedGridCopies are the configuration for the grid goal that
// Search found (TPE, 40 trials, six in parallel, seed 1) over the space
// LearningRate log-uniform in [1e-4, 1e-2], BatchSize in {32, 64, 128}, Warmup
// in [200, 2000], TargetEvery in [100, 2000], EpsilonSteps in [500, 5000] and
// the relabelled copies in [1, 8], with the hidden layers of gridDefault. The
// objective was the success rate over 100 episodes after 5,000 steps on the
// development seeds 1 and 2: 1.00 for this configuration, 0.68 and 0.65 for
// gridDefault. On the development seeds 3 to 8, which the search did not see,
// it reached 0.98 to 1.00, gridDefault 0.44 to 0.71.
var tunedGrid = dqn.Config{
	Hidden:       []int{64, 64},
	LearningRate: 0.007701,
	BatchSize:    64,
	Warmup:       1415,
	TargetEvery:  239,
	EpsilonSteps: 1360,
}

const tunedGridCopies = 7

// gridSuccess trains DQN with the hook on the grid goal and returns the
// success rate of its greedy policy.
func gridSuccess(cfg dqn.Config, copies int, seed uint64) (float64, error) {
	ctx := context.Background()
	e, err := envs.NewGridGoal(10)
	if err != nil {
		return 0, err
	}
	run := cfg
	run.TotalSteps, run.Seed = gridSteps, seed
	if run.Relabel, err = her.Hook(e, copies, seed); err != nil {
		return 0, err
	}
	res, err := dqn.Train(ctx, e, run)
	if err != nil {
		return 0, err
	}
	ev, err := envs.NewGridGoal(10)
	if err != nil {
		return 0, err
	}
	return her.Success(ctx, ev, dqn.Greedy(res.Q), gridEpisodes, gridEvalSeed)
}

// TestTunedGridGate is the gate of the tuned grid-goal configuration (v0.40),
// declared before the run under method 2 of docs/gates.md. DQN with the
// hindsight hook trains for 5,000 steps on the 10 × 10 grid goal on each
// confirmation seed, with gridDefault (four copies) and with tunedGrid (seven
// copies); the score is the success rate of the greedy policy over 200
// episodes (evaluation seed 1001). The gate passes when the tuned
// configuration's success rate has an IQM of at least 0.9 with 70 % of the
// seeds at 0.9 or more, and the probability that a tuned run succeeds more
// often than a default run has a 95 % bootstrap interval whose lower end is
// above 0.5.
//
// Result of the declared run: met. The tuned configuration succeeded on 0.975
// to 1.000 of the episodes (IQM 0.993 [0.987, 0.997], every seed), the default
// on 0.430 to 0.740; probability of improvement 1.00 [1.00, 1.00].
func TestTunedGridGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	scores := func(cfg dqn.Config, copies int) ([]float64, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
			return gridSuccess(cfg, copies, seed)
		})
	}
	def, err := scores(gridDefault, gridDefaultCopies)
	if err != nil {
		t.Fatal(err)
	}
	tuned, err := scores(tunedGrid, tunedGridCopies)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("grid goal success after %d steps, seeds %v: default %.3f, tuned %.3f", gridSteps, gate.ConfirmSeeds, def, tuned)
	r, err := gate.Judge(gate.ConfirmSeeds, tuned, gate.Criterion{Name: "tuned grid-goal success rate", Threshold: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
	iv, err := gate.Improvement(tuned, def)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that the tuned configuration succeeds more often: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("the tuned configuration is not shown better: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
