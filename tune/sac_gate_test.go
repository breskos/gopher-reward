package tune

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/gate"
	"github.com/breskos/gopher-reward/sac"
)

// tunedSAC is the SAC configuration for the pendulum that Search found (TPE,
// 30 trials, six in parallel, seed 1) over the space LearningRate log-uniform
// in [1e-4, 1e-2], Tau log-uniform in [1e-3, 0.1], UpdatesPerStep in [1, 4],
// Warmup in [100, 2000] and BatchSize in {64, 128, 256}. The objective was the
// mean deterministic return over 20 episodes after 4,000 steps on the
// development seeds 1 and 2: −175.9 for this configuration, −212.1 and −960.6
// for the default.
var tunedSAC = sac.Config{
	LearningRate:   0.002254,
	Tau:            0.008371,
	UpdatesPerStep: 3,
	Warmup:         917,
	BatchSize:      256,
}

// TestTunedSACGate is the second gate of v0.31, declared before the run under
// method 2 of docs/gates.md. SAC with the default configuration and with
// tunedSAC trains for 4,000 steps on the pendulum on each confirmation seed.
// The score is the deterministic return over 50 episodes (evaluation seed
// 1001). The gate passes when the probability that a tuned run returns more
// than a default run has a 95 % bootstrap interval whose lower end is above
// 0.5. Both sets of scores are reported.
func TestTunedSACGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	scores := func(cfg sac.Config) ([]float64, error) {
		return gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
			e, err := envs.NewPendulum(nil)
			if err != nil {
				return 0, err
			}
			run := cfg
			run.TotalSteps, run.Seed = 4000, seed
			res, err := sac.Train(context.Background(), e, run)
			if err != nil {
				return 0, err
			}
			sum, err := eval.Run(context.Background(), e, sac.Deterministic(res), eval.Config{Episodes: 50, Seed: 1001})
			return sum.MeanReturn, err
		})
	}
	def, err := scores(sac.Config{})
	if err != nil {
		t.Fatal(err)
	}
	tuned, err := scores(tunedSAC)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("pendulum return after 4,000 steps, seeds %v: default %.1f, tuned %.1f; medians %.1f and %.1f",
		gate.ConfirmSeeds, def, tuned, gate.Median(def), gate.Median(tuned))
	iv, err := gate.Improvement(tuned, def)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("probability that the tuned configuration returns more: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("the tuned configuration is not shown better: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
