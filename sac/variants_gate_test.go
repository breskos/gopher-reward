package sac

import (
	"context"
	"sync"
	"testing"

	"github.com/breskos/gopher-reward/envs"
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
// reaches a return of −200 in fewer steps than SAC on average, on the fresh
// seeds 81 to 86. The variants are not compared at the default settings, which
// were slower than SAC.
func TestCrossQWithAdamBeta05IsFasterThanSACOnThePendulum(t *testing.T) {
	if testing.Short() {
		t.Skip("trains twelve policies")
	}
	seeds := []uint64{81, 82, 83, 84, 85, 86}
	sacSteps := make([]int, len(seeds))
	crossSteps := make([]int, len(seeds))
	var wg sync.WaitGroup
	run := func(out []int, i int, cfg Config, seed uint64) {
		defer wg.Done()
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Error(err)
			return
		}
		cfg.Seed = seed
		res, err := Train(context.Background(), e, cfg)
		if err != nil {
			t.Error(err)
			return
		}
		out[i] = stepsToReturn(res.Returns, -200)
	}
	for i, seed := range seeds {
		wg.Add(2)
		go run(sacSteps, i, Config{TotalSteps: 25000}, seed)
		go run(crossSteps, i, Config{TotalSteps: 25000, CrossQ: true, Beta1: 0.5, Hidden: []int{256, 256}}, seed)
	}
	wg.Wait()
	if t.Failed() {
		return
	}
	sacMean, crossMean := 0.0, 0.0
	for i, seed := range seeds {
		t.Logf("seed %d: steps to −200, SAC %d, CrossQ %d", seed, sacSteps[i], crossSteps[i])
		if crossSteps[i] < 0 {
			t.Errorf("seed %d: CrossQ never reaches −200 within 25,000 steps", seed)
		}
		sacMean += float64(sacSteps[i])
		crossMean += float64(crossSteps[i])
	}
	sacMean /= float64(len(seeds))
	crossMean /= float64(len(seeds))
	t.Logf("mean steps to −200: SAC %.0f, CrossQ %.0f", sacMean, crossMean)
	if crossMean >= sacMean {
		t.Errorf("CrossQ mean %.0f steps, SAC %.0f: CrossQ is not faster", crossMean, sacMean)
	}
}
