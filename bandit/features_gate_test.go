package bandit

import (
	"testing"

	"github.com/breskos/gopher-reward/internal/gate"
)

// TestSharedFeaturesGate is the first gate of v0.32, declared before the run
// under method 2 of docs/gates.md. On the pricing task with action features
// (20 prices, a customer segment, a known optimal price; features_task_test.go)
// the shared model (SharedLinUCB over (1, p, p², s·p²), Alpha 2) and separate
// per-price models (LinUCB over (1, s), Alpha 2) play up to 20,000 rounds on
// each confirmation seed. The score is the number of rounds after which the
// mean expected revenue of the last 200 rounds is at least 99 % of the
// optimum's; 95 %, the roadmap's level, is met by both within the first
// window, so it does not tell them apart. The score of a seed is the shared
// model's rounds divided by the separate models'; the gate passes when the IQM
// of the ratio is at most 0.99 and at least 70 % of the seeds are. On the
// development seeds 1 to 5 the shared model needed 403 to 557 rounds, the
// separate models 1,137 to 3,213; with Alpha 1 the separate models never
// tried the higher prices and stayed below 99 %.
func TestSharedFeaturesGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: plays up to 400,000 rounds, run without -short")
	}
	ratios, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (float64, error) {
		a, err := sharedRounds(seed, 20000, 2)
		if err != nil {
			return 0, err
		}
		b, err := separateRounds(seed, 20000, 2)
		if err != nil {
			return 0, err
		}
		t.Logf("seed %d: shared %d rounds, separate %d", seed, a, b)
		return float64(a) / float64(b), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := gate.Judge(gate.ConfirmSeeds, ratios, gate.Criterion{Name: "rounds of the shared model over the separate models'", Threshold: 0.99, AtMost: true})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

// TestNeuralFeaturesGate is the second gate of v0.32, declared before the run
// under method 2. On the non-linear bump task (10 candidates with three
// features, reward exp(−2‖x − c‖²); features_task_test.go) the neural-linear
// model (defaults, Alpha 0.1) plays 3,000 rounds on each confirmation seed.
// The score is its reward over the last 500 rounds divided by the oracle's;
// the gate passes when the IQM is at least 0.9 and at least 70 % of the seeds
// are. The shared linear model on the raw features is played on the same
// seeds and reported. On the development seeds 1 to 3 the neural model
// reached 0.998 to 0.999, the linear model 0.62 to 0.64.
func TestNeuralFeaturesGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains ten networks, run without -short")
	}
	type pair struct{ neural, linear float64 }
	out, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (pair, error) {
		n, err := NewNeuralLinear(NeuralConfig{Dim: 3, Alpha: 0.1, Seed: seed})
		if err != nil {
			return pair{}, err
		}
		rn, err := playBump(n, seed, 3000, 500)
		if err != nil {
			return pair{}, err
		}
		l, err := NewSharedLinUCB(SharedConfig{Dim: 3, Alpha: 0.1})
		if err != nil {
			return pair{}, err
		}
		rl, err := playBump(l, seed, 3000, 500)
		return pair{rn, rl}, err
	})
	if err != nil {
		t.Fatal(err)
	}
	neural := make([]float64, len(out))
	linear := make([]float64, len(out))
	for i, p := range out {
		neural[i], linear[i] = p.neural, p.linear
	}
	t.Logf("seeds %v: neural %v, linear %v (reported)", gate.ConfirmSeeds, neural, linear)
	r, err := gate.Judge(gate.ConfirmSeeds, neural, gate.Criterion{Name: "reward of the neural model over the oracle's", Threshold: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}

// TestNeuralUCBGate is the gate of NeuralUCB (v0.41), declared before the run
// under method 2. On the bump task of TestNeuralFeaturesGate, NeuralUCB
// (defaults, Alpha 0.1) plays 3,000 rounds on each confirmation seed. The
// score is its reward over the last 500 rounds divided by the oracle's; the
// gate passes when the IQM is at least 0.9 and at least 70 % of the seeds are.
// The reward over all 3,000 rounds, which counts the cost of exploring, is
// reported for NeuralUCB and the neural-linear model. On the development seeds
// 1 to 5 NeuralUCB reached 0.998 to 0.999 over the last 500 rounds; over all
// rounds it reached 0.89 to 0.94 and the neural-linear model 0.97.
func TestNeuralUCBGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: trains twenty networks, run without -short")
	}
	type res struct{ last, all, linearAll float64 }
	out, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (res, error) {
		cfg := NeuralConfig{Dim: 3, Alpha: 0.1, Seed: seed}
		u, err := NewNeuralUCB(cfg)
		if err != nil {
			return res{}, err
		}
		last, err := playBump(u, seed, 3000, 500)
		if err != nil {
			return res{}, err
		}
		u2, _ := NewNeuralUCB(cfg)
		all, err := playBump(u2, seed, 3000, 3000)
		if err != nil {
			return res{}, err
		}
		l, _ := NewNeuralLinear(cfg)
		linearAll, err := playBump(l, seed, 3000, 3000)
		return res{last, all, linearAll}, err
	})
	if err != nil {
		t.Fatal(err)
	}
	var last, all, linearAll []float64
	for _, r := range out {
		last, all, linearAll = append(last, r.last), append(all, r.all), append(linearAll, r.linearAll)
	}
	t.Logf("seeds %v: NeuralUCB last 500 %v; all rounds NeuralUCB %v, neural-linear %v (reported)", gate.ConfirmSeeds, last, all, linearAll)
	r, err := gate.Judge(gate.ConfirmSeeds, last, gate.Criterion{Name: "reward of NeuralUCB over the oracle's", Threshold: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	gate.Assert(t, r)
}
