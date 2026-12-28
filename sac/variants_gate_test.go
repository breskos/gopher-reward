package sac

import (
	"context"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/gate"
)

// stepsToReturn returns the environment steps until the mean of five training
// episodes reaches the threshold, or −1 if it never does within the run. The
// pendulum's episodes are 200 steps long.
func stepsToReturn(returns []float64, threshold float64) int {
	for k := 4; k < len(returns); k++ {
		m := 0.0
		for _, r := range returns[k-4 : k+1] {
			m += r
		}
		if m/5 >= threshold {
			return 200 * (k + 1)
		}
	}
	return -1
}

// TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum is the v0.16 gate for
// the pendulum: CrossQ with Adam's first moment at 0.5 and 256-unit critics
// (the CrossQ paper's optimizer setting, found on the tuning seeds 11 to 16)
// reaches a return of −200 in fewer steps than SAC.
//
// Version 2, declared before the run under method 2 of docs/gates.md: both
// learners train for 25,000 steps on the ten confirmation seeds; the score of a
// run is the number of steps until the mean of five training episodes reaches
// −200, and 25,200 when it never does. The gate passes when the probability
// that a CrossQ run needs fewer steps than a SAC run has a 95 % bootstrap
// interval whose lower end is above 0.5. Version 1 compared the means on the
// seeds 81 to 86 and was met; its result is kept in docs/gates.md.
func TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	crossQAgainstSAC(t, gate.ConfirmSeeds, Config{CrossQ: true, Beta1: 0.5, Hidden: []int{256, 256}})
}

// TestCrossQWithBatchNormIsFasterThanSACOnThePendulum is version 3 of the
// gate, declared before the run under method 2 of docs/gates.md. It is version
// 2 with one change: the critics are normalized with batch normalization as
// in the CrossQ paper (Config.BatchNorm with the paper's batch
// renormalization, r_max 3, d_max 5, warm-up 100,000 updates), not with layer
// normalization. Within 25,000 steps the warm-up is not over, so the critics
// use plain batch normalization throughout, as the paper's runs do at that
// stage. β₁ 0.5 and 256-unit critics stay. It runs on the fresh seeds 111 to
// 120, since version 2 spent the confirmation seeds; the score and the pass
// rule are those of version 2: the probability that a CrossQ run needs fewer
// steps to −200 than a SAC run has a 95 % interval whose lower end is above
// 0.5. No development run of this setting preceded the declaration.
func TestCrossQWithBatchNormIsFasterThanSACOnThePendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty policies, run without -short")
	}
	bn := nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100_000}
	crossQAgainstSAC(t, gate.NextSeeds, Config{CrossQ: true, Beta1: 0.5, Hidden: []int{256, 256}, BatchNorm: &bn})
}

// crossQAgainstSAC trains SAC and the CrossQ config for 25,000 steps on each
// seed and fails unless CrossQ is shown to need fewer steps to −200.
func crossQAgainstSAC(t *testing.T, seeds []uint64, cross Config) {
	t.Helper()
	const budget = 25000
	steps := func(cfg Config) ([]float64, error) {
		return gate.Run(seeds, func(seed uint64) (float64, error) {
			e, err := envs.NewPendulum(nil)
			if err != nil {
				return 0, err
			}
			run := cfg
			run.TotalSteps, run.Seed = budget, seed
			res, err := Train(context.Background(), e, run)
			if err != nil {
				return 0, err
			}
			n := stepsToReturn(res.Returns, -200)
			if n < 0 {
				n = budget + 200
			}
			return float64(n), nil
		})
	}
	sacSteps, err := steps(Config{})
	if err != nil {
		t.Fatal(err)
	}
	crossSteps, err := steps(cross)
	if err != nil {
		t.Fatal(err)
	}
	neg := func(v []float64) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = -x
		}
		return out
	}
	iv, err := gate.Improvement(neg(crossSteps), neg(sacSteps))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("steps to −200 per seed %v: SAC %v, CrossQ %v; medians SAC %.0f, CrossQ %.0f",
		seeds, sacSteps, crossSteps, gate.Median(sacSteps), gate.Median(crossSteps))
	t.Logf("probability that CrossQ is faster: %.2f [%.2f, %.2f]", iv.Point, iv.Low, iv.High)
	if iv.Low <= 0.5 {
		t.Errorf("CrossQ is not shown faster: probability %.2f, lower end %.2f is not above 0.5", iv.Point, iv.Low)
	}
}
