package dqn

import (
	"bytes"
	"context"
	"io"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/transition"
)

func TestSupportIsEvenlySpaced(t *testing.T) {
	s := Config{Atoms: 5, VMin: -2, VMax: 2}.support()
	want := []float64{-2, -1, 0, 1, 2}
	for i := range want {
		if math.Abs(s[i]-want[i]) > 1e-12 {
			t.Fatalf("support %v, want %v", s, want)
		}
	}
	if (Config{}).support() != nil {
		t.Fatal("a config without Atoms has a support")
	}
}

// The projection keeps the mass and the mean when no atom is clipped, puts a
// value on an atom onto that atom, splits a value between atoms in proportion
// to the distances, and clips values beyond the support.
func TestProjectOntoTheSupport(t *testing.T) {
	support := []float64{0, 1, 2, 3, 4}
	m := make([]float64, 5)

	project(m, support, nil, 2, 0)
	if m[2] != 1 {
		t.Fatalf("terminal reward on an atom: %v", m)
	}
	project(m, support, nil, 1.25, 0)
	if math.Abs(m[1]-0.75) > 1e-12 || math.Abs(m[2]-0.25) > 1e-12 {
		t.Fatalf("terminal reward between atoms: %v", m)
	}
	project(m, support, nil, 9, 0)
	if m[4] != 1 {
		t.Fatalf("reward above the support: %v", m)
	}
	project(m, support, nil, -3, 0)
	if m[0] != 1 {
		t.Fatalf("reward below the support: %v", m)
	}

	// p over atoms 0..2 only, shifted by 0.5 and shrunk by 0.5: no clipping.
	p := []float64{0.2, 0.5, 0.3, 0, 0}
	project(m, support, p, 0.5, 0.5)
	var mass, mean, wantMean float64
	for j := range m {
		mass += m[j]
		mean += m[j] * support[j]
		wantMean += p[j] * (0.5 + 0.5*support[j])
	}
	if math.Abs(mass-1) > 1e-12 || math.Abs(mean-wantMean) > 1e-12 {
		t.Fatalf("mass %g, mean %g, want 1 and %g", mass, mean, wantMean)
	}

	// With clipping the mass stays one.
	project(m, support, []float64{0.1, 0.1, 0.2, 0.2, 0.4}, 1, 0.99)
	mass = 0
	for _, v := range m {
		if v < 0 {
			t.Fatalf("negative mass %v", m)
		}
		mass += v
	}
	if math.Abs(mass-1) > 1e-12 {
		t.Fatalf("mass %g after clipping", mass)
	}
}

// categoricalGradient is the derivative of the cross-entropy: a finite
// difference agrees with it, and the returned divergence is the KL divergence.
func TestCategoricalGradientMatchesTheCrossEntropy(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	const k = 7
	logits := randomVector(rng, k)
	target := softmax(randomVector(rng, k))
	target[3] = 0 // an atom without target mass
	var sum float64
	for _, v := range target {
		sum += v
	}
	for i := range target {
		target[i] /= sum
	}
	dz := make([]float64, k)
	kl := categoricalGradient(logits, target, 0.7, dz)
	ce := func(l []float64) float64 {
		p := softmax(l)
		var total float64
		for j := range p {
			total -= target[j] * math.Log(p[j])
		}
		return 0.7 * total
	}
	const h = 1e-6
	for j := range k {
		lp := append([]float64(nil), logits...)
		lm := append([]float64(nil), logits...)
		lp[j] += h
		lm[j] -= h
		if num := (ce(lp) - ce(lm)) / (2 * h); math.Abs(num-dz[j]) > 1e-6 {
			t.Fatalf("atom %d: gradient %g, finite difference %g", j, dz[j], num)
		}
	}
	var entropy float64
	for _, v := range target {
		if v > 0 {
			entropy -= v * math.Log(v)
		}
	}
	if want := ce(logits)/0.7 - entropy; math.Abs(kl-want) > 1e-9 {
		t.Fatalf("divergence %g, want %g", kl, want)
	}
}

// The exported value function computes the learner's values exactly, with and
// without dueling and noise.
func TestCategoricalExportComputesTheLearnersValues(t *testing.T) {
	for name, cfg := range map[string]Config{
		"plain":   {Atoms: 5, VMin: -1, VMax: 3, Hidden: []int{8}},
		"dueling": {Atoms: 4, VMin: 0, VMax: 10, Dueling: true, Hidden: []int{8, 6}},
		"noisy":   {Atoms: 3, VMin: -5, VMax: 5, Noisy: true, NoisySigma: 0.5, Dueling: true, Hidden: []int{8}},
	} {
		t.Run(name, func(t *testing.T) {
			rng := rand.New(rand.NewPCG(9, 10))
			l, err := newNetLearner(cfg, 3, 4, rng)
			if err != nil {
				t.Fatal(err)
			}
			if cfg.Noisy {
				l.sampleNoise(rng)
			}
			if _, err := l.export(); err == nil {
				t.Fatal("a categorical learner exported one network")
			}
			c := l.categorical()
			if c.Actions() != 4 || len(c.Support) != cfg.Atoms {
				t.Fatalf("%d actions and %d atoms", c.Actions(), len(c.Support))
			}
			for range 20 {
				obs := randomVector(rng, 3)
				h, _ := l.trunk.Predict(obs)
				z, _ := l.zValues(h, false)
				want := make([]float64, 4)
				l.shape.qFromZ(z, want)
				got, err := c.Predict(obs)
				if err != nil {
					t.Fatal(err)
				}
				dist, err := c.Distribution(obs)
				if err != nil {
					t.Fatal(err)
				}
				for a := range want {
					if math.Abs(got[a]-want[a]) > 1e-9 {
						t.Fatalf("action %d: exported %g, learner %g", a, got[a], want[a])
					}
					var mass, mean float64
					for j, p := range dist[a] {
						mass += p
						mean += p * c.Support[j]
					}
					if math.Abs(mass-1) > 1e-12 || math.Abs(mean-want[a]) > 1e-9 {
						t.Fatalf("action %d: distribution of mass %g and mean %g", a, mass, mean)
					}
					if want[a] < cfg.VMin-1e-12 || want[a] > cfg.VMax+1e-12 {
						t.Fatalf("value %g outside the support", want[a])
					}
				}
			}
		})
	}
}

// One update on a batch of terminal transitions moves the distribution of the
// action taken towards the reward.
func TestCategoricalUpdateMovesTowardsTheTarget(t *testing.T) {
	cfg := Config{Atoms: 11, VMin: 0, VMax: 10, Hidden: []int{16}, LearningRate: 1e-2, TotalSteps: 1}
	cfg, err := cfg.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(11, 12))
	q, err := newNetLearner(cfg, 2, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	target := q.clone()
	obs := []float64{0.3, -0.1}
	batch := make([]transition.Transition, 8)
	weights := make([]float64, len(batch))
	for i := range batch {
		batch[i] = transition.Transition{State: obs, Action: []float64{1}, Reward: 8, NextState: obs, Done: true, Probability: 1}
		weights[i] = 1
	}
	before, _ := q.categorical().Predict(obs)
	lp := learnParams{gamma: 0.99, step: newStep(cfg, rng), rng: rng}
	var errs []float64
	for range 200 {
		if errs, err = q.learn(batch, weights, target, lp); err != nil {
			t.Fatal(err)
		}
	}
	after, _ := q.categorical().Predict(obs)
	if math.Abs(after[1]-8) > 0.5 || math.Abs(after[1]-8) >= math.Abs(before[1]-8) {
		t.Fatalf("value of the action taken went from %.3f to %.3f, want near 8", before[1], after[1])
	}
	if errs[0] < 0 || errs[0] > 0.1 {
		t.Fatalf("divergence after training %g, want small and not negative", errs[0])
	}
}

// A short categorical run returns Categorical and no Q; its policy, Greedy and
// MaskedGreedy agree, and Write and ReadCategorical keep the values.
func TestCategoricalRunReturnsItsValueFunction(t *testing.T) {
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	cfg := smallDQN(2)
	cfg.Atoms, cfg.VMin, cfg.VMax, cfg.Dueling, cfg.Prioritized = 11, 0, 50, true, true
	res, err := Train(context.Background(), e, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if res.Q != nil || res.Categorical == nil {
		t.Fatalf("Q %v, Categorical %v", res.Q, res.Categorical)
	}
	var buf bytes.Buffer
	if err := res.Categorical.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadCategorical(&buf)
	if err != nil {
		t.Fatal(err)
	}
	allow := func([]float64) []bool { return []bool{true, true} }
	pol, greedy, masked, read := res.Policy(), Greedy(res.Categorical), MaskedGreedy(res.Categorical, allow), Greedy(back)
	rng := rand.New(rand.NewPCG(1, 1))
	for range 50 {
		obs := randomVector(rng, 4)
		a := pol(obs)[0]
		if greedy(obs)[0] != a || masked(obs)[0] != a || read(obs)[0] != a {
			t.Fatal("the policies of one value function disagree")
		}
		v1, _ := res.Categorical.Predict(obs)
		v2, _ := back.Predict(obs)
		for i := range v1 {
			if v1[i] != v2[i] {
				t.Fatalf("read value %g, written %g", v2[i], v1[i])
			}
		}
	}
	if _, err := eval.Run(context.Background(), e, pol, eval.Config{Episodes: 2, Seed: 1}); err != nil {
		t.Fatal(err)
	}

	masked = (&Result{Categorical: res.Categorical, mask: func([]float64) []bool { return []bool{false, true} }}).Policy()
	if masked(make([]float64, 4))[0] != 1 {
		t.Fatal("the masked policy played a forbidden action")
	}
}

func TestReadCategoricalRejectsBadInput(t *testing.T) {
	c := &Categorical{Net: smallNet(t, 6), Support: []float64{0, 1, 2}}
	var buf bytes.Buffer
	if err := c.Write(&buf); err != nil {
		t.Fatal(err)
	}
	good := buf.String()
	for name, in := range map[string]string{
		"not json":       "{",
		"unknown field":  strings.Replace(good, `"version"`, `"extra":1,"version"`, 1),
		"version":        strings.Replace(good, `"version":1`, `"version":2`, 1),
		"one atom":       strings.Replace(good, `"support":[0,1,2]`, `"support":[0]`, 1),
		"not increasing": strings.Replace(good, `"support":[0,1,2]`, `"support":[0,2,1]`, 1),
		"outputs":        strings.Replace(good, `"support":[0,1,2]`, `"support":[0,1,2,3]`, 1),
		"network":        strings.Replace(good, `"network":"`, `"network":"AAAA`, 1),
	} {
		if _, err := ReadCategorical(strings.NewReader(in)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestCategoricalConfigErrors(t *testing.T) {
	for name, c := range map[string]Config{
		"one atom":       {TotalSteps: 1, Atoms: 1, VMin: 0, VMax: 1},
		"negative atoms": {TotalSteps: 1, Atoms: -2},
		"no support":     {TotalSteps: 1, Atoms: 11},
		"reversed":       {TotalSteps: 1, Atoms: 11, VMin: 5, VMax: 1},
		"infinite":       {TotalSteps: 1, Atoms: 11, VMin: 0, VMax: math.Inf(1)},
		"with quantiles": {TotalSteps: 1, Atoms: 11, VMin: 0, VMax: 1, Quantiles: 5},
		"no hidden":      {TotalSteps: 1, Atoms: 11, VMin: 0, VMax: 1, Hidden: []int{}},
	} {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := (Config{Atoms: 11}).branchingCheck(); err == nil {
		t.Error("TrainBranching accepted Atoms")
	}
}

// A checkpoint of a categorical run resumes exactly, and a config with another
// support is refused.
func TestCategoricalResumeMatchesUninterruptedRun(t *testing.T) {
	cfg := smallDQN(7)
	cfg.Atoms, cfg.VMin, cfg.VMax, cfg.Noisy, cfg.Dueling, cfg.Double = 9, 0, 40, true, true, true
	full, cps := trainDQN(t, cfg)
	for _, cp := range cps {
		e, _ := envs.NewCartPole(nil)
		resumeCfg := cfg
		resumeCfg.CheckpointEvery = 0
		got, err := Resume(context.Background(), e, resumeCfg, roundTripDQN(t, cp))
		if err != nil {
			t.Fatalf("resume from %d steps: %v", cp.Steps, err)
		}
		requireSameDQN(t, full, got)
	}
	for name, mod := range map[string]func(*Config){
		"support":   func(c *Config) { c.VMax = 41 },
		"quantiles": func(c *Config) { c.Atoms, c.Quantiles = 0, 9 },
		"atoms":     func(c *Config) { c.Atoms = 10 },
	} {
		other := cfg
		other.CheckpointEvery = 0
		mod(&other)
		e, _ := envs.NewCartPole(nil)
		if _, err := Resume(context.Background(), e, other, roundTripDQN(t, cps[0])); err == nil {
			t.Errorf("%s: a checkpoint resumed under another distribution", name)
		}
	}
}

// newStep is the optimizer step of a run with cfg.
func newStep(cfg Config, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}
}

// smallNet is a network with four inputs and the given number of outputs.
func smallNet(t *testing.T, outputs int) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Inputs: 4, Hidden: []int{5}, Outputs: outputs, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// On a two-step chain with known values the bootstrapped targets lead to them:
// from s1 the episode ends with reward 1 (Q 1), from s0 it moves to s1 with
// reward 0 (Q 0.9 with γ 0.9), for both actions.
func TestCategoricalLearnsATwoStepChain(t *testing.T) {
	cfg := Config{Atoms: 21, VMin: 0, VMax: 2, Hidden: []int{16}, LearningRate: 3e-3, TotalSteps: 1, Gamma: 0.9}
	cfg, err := cfg.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(13, 14))
	q, err := newNetLearner(cfg, 2, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	s0, s1 := []float64{1, 0}, []float64{0, 1}
	var batch []transition.Transition
	for a := range 2 {
		batch = append(batch,
			transition.Transition{State: s0, Action: []float64{float64(a)}, Reward: 0, NextState: s1, Probability: 1},
			transition.Transition{State: s1, Action: []float64{float64(a)}, Reward: 1, NextState: s1, Done: true, Probability: 1})
	}
	weights := []float64{1, 1, 1, 1}
	lp := learnParams{gamma: cfg.Gamma, step: newStep(cfg, rng), rng: rng}
	target := q.clone()
	for i := range 1500 {
		if _, err := q.learn(batch, weights, target, lp); err != nil {
			t.Fatal(err)
		}
		if i%50 == 0 {
			target = q.clone()
		}
	}
	c := q.categorical()
	v0, _ := c.Predict(s0)
	v1, _ := c.Predict(s1)
	for a := range 2 {
		if math.Abs(v1[a]-1) > 0.03 || math.Abs(v0[a]-0.9) > 0.03 {
			t.Fatalf("action %d: Q(s0) %.3f, Q(s1) %.3f; want 0.9 and 1", a, v0[a], v1[a])
		}
	}
}

// An incomplete value function returns errors instead of panicking.
func TestIncompleteCategoricalReturnsErrors(t *testing.T) {
	net := smallNet(t, 6)
	var nilC *Categorical
	for name, c := range map[string]*Categorical{
		"nil":       nilC,
		"zero":      {},
		"no layers": {Net: &nn.Network{}, Support: []float64{0, 1}},
		"one atom":  {Net: net, Support: []float64{0}},
		"misfit":    {Net: net, Support: []float64{0, 1, 2, 3}},
	} {
		if _, err := c.Predict([]float64{0, 0, 0, 0}); err == nil {
			t.Errorf("%s: Predict accepted it", name)
		}
		if _, err := c.Distribution([]float64{0, 0, 0, 0}); err == nil {
			t.Errorf("%s: Distribution accepted it", name)
		}
		if c.Actions() != 0 {
			t.Errorf("%s: %d actions", name, c.Actions())
		}
		if err := c.Write(io.Discard); err == nil {
			t.Errorf("%s: Write accepted it", name)
		}
	}
	ok := &Categorical{Net: net, Support: []float64{0, 1, 2}}
	if ok.Actions() != 2 {
		t.Fatalf("%d actions, want 2", ok.Actions())
	}
}
