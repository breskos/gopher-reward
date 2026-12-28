package dqn

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/transition"
)

// The mapping from raw outputs to quantile values is linear, and toRaw is its
// transpose: ⟨dz, toZ(raw)⟩ = ⟨toRaw(dz), raw⟩ for every pair.
func TestShapeIsLinearAndToRawIsItsTranspose(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, s := range []netShape{
		newShape(3, 1, false, nil),
		newShape(3, 1, true, nil),
		newShape(4, 5, false, nil),
		newShape(4, 5, true, nil),
	} {
		raw := randomVector(rng, s.raw)
		dz := randomVector(rng, s.z)
		z := make([]float64, s.z)
		s.toZ(raw, z)
		dr := make([]float64, s.raw)
		s.toRaw(dz, dr)
		if d := math.Abs(dot(dz, z) - dot(dr, raw)); d > 1e-9 {
			t.Fatalf("shape %+v: adjoint identity off by %g", s, d)
		}
	}
}

// Dueling values are V + A − mean A: the advantages of an action set sum to zero
// after centering, so adding a constant to all advantages changes nothing.
func TestDuelingIgnoresTheMeanOfTheAdvantages(t *testing.T) {
	s := newShape(4, 1, true, nil)
	raw := []float64{1, 2, 3, 4, 0.5}
	shifted := []float64{2, 3, 4, 5, 0.5}
	z1 := make([]float64, s.z)
	z2 := make([]float64, s.z)
	s.toZ(raw, z1)
	s.toZ(shifted, z2)
	for i := range z1 {
		if math.Abs(z1[i]-z2[i]) > 1e-12 {
			t.Fatalf("action %d: %g vs %g", i, z1[i], z2[i])
		}
	}
}

// The folded network computes the values of the learner exactly, with and without
// the variants, and the noise is not part of the folded network.
func TestFoldedNetworkComputesTheLearnersValues(t *testing.T) {
	for name, cfg := range map[string]Config{
		"dueling":   {Dueling: true, Hidden: []int{8}},
		"quantiles": {Quantiles: 5, Hidden: []int{8, 6}},
		"both":      {Dueling: true, Quantiles: 4, Hidden: []int{8}},
		"noisy":     {Noisy: true, NoisySigma: 0.5, Hidden: []int{8}},
	} {
		t.Run(name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(3, 4))
			l, err := newNetLearner(cfg, 3, 4, rng)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.Noisy {
				l.sampleNoise(rng)
			}
			folded, err := l.export()
			if err != nil {
				t.Fatal(err)
			}
			if folded.OutputSize() != 4 {
				t.Fatalf("folded network has %d outputs, want 4", folded.OutputSize())
			}
			for range 20 {
				obs := randomVector(rng, 3)
				h, err := l.trunk.Predict(obs)
				if err != nil {
					t.Fatal(err)
				}
				z, err := l.zValues(h, false) // the noise-free values
				if err != nil {
					t.Fatal(err)
				}
				want := make([]float64, 4)
				l.shape.qFromZ(z, want)
				got, err := folded.Predict(obs)
				if err != nil {
					t.Fatal(err)
				}
				for a := range want {
					if math.Abs(got[a]-want[a]) > 1e-9 {
						t.Fatalf("action %d: folded %g, learner %g", a, got[a], want[a])
					}
				}
			}
		})
	}
}

// quantileGradient is the derivative of the quantile loss: a finite difference of
// the loss in each quantile value agrees with it.
func TestQuantileGradientMatchesTheLoss(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	const k = 6
	ys := randomVector(rng, 5)
	for i := range ys {
		ys[i] *= 3 // some targets lie beyond the Huber threshold
	}
	z := randomVector(rng, k)
	dz := make([]float64, k)
	quantileGradient(z, ys, k, 1, dz)
	loss := func(z []float64) float64 {
		var total float64
		for j := range k {
			tau := (2*float64(j) + 1) / (2 * float64(k))
			for _, y := range ys {
				u := y - z[j]
				ind := 0.0
				if u < 0 {
					ind = 1
				}
				total += math.Abs(tau-ind) * huber(u, quantileKappa)
			}
		}
		return total / float64(k*k)
	}
	const h = 1e-6
	for j := range k {
		zp := append([]float64(nil), z...)
		zm := append([]float64(nil), z...)
		zp[j] += h
		zm[j] -= h
		num := (loss(zp) - loss(zm)) / (2 * h)
		if math.Abs(num-dz[j]) > 1e-6 {
			t.Fatalf("quantile %d: gradient %g, finite difference %g", j, dz[j], num)
		}
	}
}

func huber(u, delta float64) float64 {
	if math.Abs(u) <= delta {
		return 0.5 * u * u
	}
	return delta * (math.Abs(u) - delta/2)
}

// With NSteps three, a return stores the discounted sum of three rewards from the
// first step, and a terminal step ends every window.
func TestNStepReturnsStoreTheDiscountedSums(t *testing.T) {
	cfg := Config{NSteps: 3, Gamma: 0.5}
	buffer, err := newReplay(100, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	var window []pending
	step := func(obs float64, reward float64, term, trunc bool) {
		st := env.Step{Observation: []float64{obs + 1}, Reward: reward, Terminated: term, Truncated: trunc}
		window, err = storeStep(buffer, window, cfg, []float64{obs}, 0, st, 0)
		if err != nil {
			t.Fatal(err)
		}
	}
	step(0, 1, false, false)
	step(1, 2, false, false)
	step(2, 3, false, false) // first window complete: 1 + 0.5·2 + 0.25·3
	step(3, 4, false, false) // second: 2 + 0.5·3 + 0.25·4
	log := buffer.log.Snapshot()
	if len(log) != 2 {
		t.Fatalf("stored %d transitions, want 2", len(log))
	}
	if math.Abs(log[0].Reward-2.75) > 1e-12 || log[0].State[0] != 0 || log[0].Done {
		t.Fatalf("first return %+v, want reward 2.75 from state 0 not done", log[0])
	}
	if math.Abs(log[1].Reward-4.5) > 1e-12 || log[1].State[0] != 1 {
		t.Fatalf("second return %+v, want reward 4.5 from state 1", log[1])
	}
	step(4, 5, true, false) // terminal: window [2,3,4,5] → three complete ends, all done
	log = buffer.log.Snapshot()
	if len(log) != 5 {
		t.Fatalf("stored %d transitions after the terminal step, want 5", len(log))
	}
	for _, tr := range log[2:] {
		if !tr.Done {
			t.Fatalf("transition %+v after a terminal step is not done", tr)
		}
	}
	if len(window) != 0 {
		t.Fatalf("window not empty after a terminal step: %d", len(window))
	}
}

// A truncated episode drops the incomplete window: its last steps have no
// successor n steps ahead.
func TestNStepDropsIncompleteWindowsAtTruncation(t *testing.T) {
	cfg := Config{NSteps: 3, Gamma: 0.9}
	buffer, err := newReplay(100, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	var window []pending
	for i := range 4 {
		st := env.Step{Observation: []float64{float64(i + 1)}, Reward: 1, Truncated: i == 3}
		window, err = storeStep(buffer, window, cfg, []float64{float64(i)}, 0, st, 0)
		if err != nil {
			t.Fatal(err)
		}
	}
	if n := buffer.log.Len(); n != 2 {
		t.Fatalf("stored %d transitions, want 2 (the incomplete window is dropped)", n)
	}
	if len(window) != 0 {
		t.Fatalf("window not cleared at truncation: %d", len(window))
	}
}

// With one step, every step is stored as it is, as before the n-step returns.
func TestOneStepStoresEveryStep(t *testing.T) {
	cfg := Config{NSteps: 1, Gamma: 0.9}
	buffer, err := newReplay(100, false, 0)
	if err != nil {
		t.Fatal(err)
	}
	var window []pending
	st := env.Step{Observation: []float64{1}, Reward: 2, Terminated: true}
	window, err = storeStep(buffer, window, cfg, []float64{0}, 0, st, 0.9)
	if err != nil {
		t.Fatal(err)
	}
	want := transition.Transition{State: []float64{0}, Action: []float64{0}, Reward: 2, NextState: []float64{1}, Done: true, Probability: 1}
	got := buffer.log.Snapshot()
	if len(got) != 1 || got[0].Reward != want.Reward || !got[0].Done || got[0].NextState[0] != 1 || len(window) != 0 {
		t.Fatalf("stored %+v with window %d, want %+v", got, len(window), want)
	}
}

func TestVariantsNeedAHiddenLayer(t *testing.T) {
	_, err := Config{TotalSteps: 10, Dueling: true, Hidden: []int{}}.withDefaults()
	if err == nil {
		t.Fatal("dueling without a hidden layer was accepted")
	}
	if _, err := (Config{TotalSteps: 10, NSteps: -1}).withDefaults(); err == nil {
		t.Fatal("negative NSteps was accepted")
	}
	if _, err := (Config{TotalSteps: 10, Noisy: true, NoisySigma: -1}).withDefaults(); err == nil {
		t.Fatal("negative NoisySigma was accepted")
	}
}

// Every variant learns cart-pole with the same budget as standard DQN, which
// reaches well above random play (about 22) within 40,000 steps for seed 1.
func TestVariantsLearnCartPole(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several networks")
	}
	cases := map[string]Config{
		"dueling":   {Dueling: true, Double: true, Tau: 0.01},
		"quantiles": {Quantiles: 16, Double: true, Tau: 0.01},
		"noisy":     {Noisy: true, Double: true, Tau: 0.01},
		"n-step":    {NSteps: 3, Double: true, Tau: 0.01},
	}
	for name, cfg := range cases {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			e, err := envs.NewCartPole(nil)
			if err != nil {
				t.Fatal(err)
			}
			cfg.TotalSteps = 40_000
			cfg.LearningRate = 1e-3
			cfg.Seed = 1
			res, err := Train(context.Background(), e, cfg)
			if err != nil {
				t.Fatal(err)
			}
			if res.Q.OutputSize() != 2 {
				t.Fatalf("result has %d outputs, want 2 actions", res.Q.OutputSize())
			}
			sum, err := eval.Run(context.Background(), e, Greedy(res.Q), eval.Config{Episodes: 50, Seed: 1001})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: greedy return %.1f after %d steps", name, sum.MeanReturn, res.Steps)
			if sum.MeanReturn < 100 {
				t.Fatalf("%s reaches %.1f, want at least 100 (random play is about 22)", name, sum.MeanReturn)
			}
		})
	}
}

func randomVector(rng *rand.Rand, n int) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = rng.NormFloat64()
	}
	return v
}

func dot(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
