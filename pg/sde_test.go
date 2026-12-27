package pg

import (
	"bytes"
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/rollout"
)

// sdeCase is one step of a Gaussian policy with state-dependent noise and the
// loss of that step as a function of the mean and the log deviations.
func sdeCase(t *testing.T, m Method) (*polHead, []float64) {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 2))
	actor, err := newMeanActor(3, 2, []int{4}, rng)
	if err != nil {
		t.Fatal(err)
	}
	s := newSDE(4, 2, -1)
	for i := range s.logSigma {
		s.logSigma[i] = -1 + 0.3*rng.NormFloat64()
	}
	obs := []float64{0.3, -0.4, 0.8}
	h := &polHead{
		steps:  []rollout.Step{{Obs: obs, Vector: []float64{0.4, -0.7}, LogProb: -2.1}},
		adv:    []float64{0.9},
		method: m, eps: 0.2, dim: 2, sde: s, body: sdeBody(actor),
	}
	y, err := actor.Predict(obs)
	if err != nil {
		t.Fatal(err)
	}
	// An old log-probability close to the current one keeps the PPO ratio
	// inside the clip range, so the surrogate has a gradient.
	h.steps[0].LogProb = h.sde.logp(y, h.steps[0].Vector, h.features(0)) - 0.05
	return h, y
}

// The gradients of the loss with respect to the mean and to every log standard
// deviation agree with central differences, for PPO and A2C.
func TestSDEGradientMatchesFiniteDifferences(t *testing.T) {
	for _, m := range []Method{PPO, A2C} {
		h, y := sdeCase(t, m)
		const beta, eps = 0.01, 1e-6
		dz := make([]float64, len(y))
		gs := make([]float64, len(h.sde.logSigma))
		h.sdeGrad(0, y, dz, gs, beta)
		loss := func(y []float64) float64 {
			return h.sdeGrad(0, y, make([]float64, len(y)), make([]float64, len(gs)), beta)
		}
		for j := range y {
			up, down := slices.Clone(y), slices.Clone(y)
			up[j] += eps
			down[j] -= eps
			num := (loss(up) - loss(down)) / (2 * eps)
			if math.Abs(num-dz[j]) > 1e-6*math.Max(1, math.Abs(num)) {
				t.Errorf("%v: d loss/d mean %d: analytic %g, numerical %g", m, j, dz[j], num)
			}
		}
		for k := range h.sde.logSigma {
			orig := h.sde.logSigma[k]
			h.sde.logSigma[k] = orig + eps
			up := loss(y)
			h.sde.logSigma[k] = orig - eps
			down := loss(y)
			h.sde.logSigma[k] = orig
			num := (up - down) / (2 * eps)
			if math.Abs(num-gs[k]) > 1e-6*math.Max(1, math.Abs(num)) {
				t.Errorf("%v: d loss/d log σ %d: analytic %g, numerical %g", m, k, gs[k], num)
			}
		}
	}
}

// Outside the clamp range a log deviation gets no gradient, as with the
// network's log standard deviation.
func TestSDEGradientIsZeroOutsideTheRange(t *testing.T) {
	h, y := sdeCase(t, PPO)
	h.sde.logSigma[0] = logStdMax + 1
	gs := make([]float64, len(h.sde.logSigma))
	h.sdeGrad(0, y, make([]float64, len(y)), gs, 0.01)
	if gs[0] != 0 {
		t.Fatalf("gradient %g outside the range, want 0", gs[0])
	}
}

// Within a draw the noise is a function of the state: the same features give
// the same action, and the sampled actions have the variance of the model.
func TestSDENoiseDependsOnTheState(t *testing.T) {
	s := newSDE(3, 1, -0.5)
	rng := rand.New(rand.NewPCG(4, 5))
	s.resample(rng)
	z := []float64{0.5, -0.2, 0.9}
	y := []float64{0.1}
	a, b := s.sample(y, z), s.sample(y, z)
	if a[0] != b[0] {
		t.Fatalf("the same state gave %v and %v within one draw", a, b)
	}
	v := make([]float64, 1)
	s.variances(z, v)
	sum, sq := 0.0, 0.0
	const n = 20000
	for range n {
		s.resample(rng)
		d := s.sample(y, z)[0] - y[0]
		sum += d
		sq += d * d
	}
	mean := sum / n
	variance := sq/n - mean*mean
	if math.Abs(mean) > 0.02 || math.Abs(variance-v[0]) > 0.05*v[0] {
		t.Fatalf("noise mean %g, variance %g, want 0 and %g", mean, variance, v[0])
	}
}

func TestGSDEConfigChecks(t *testing.T) {
	c, err := Config{Method: PPO, TotalSteps: 10, GSDE: true}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.SDELogStd != -2 || c.SDEEvery != 8 {
		t.Errorf("defaults: log std %v, every %d", c.SDELogStd, c.SDEEvery)
	}
	for name, bad := range map[string]Config{
		"trpo":           {Method: TRPO, TotalSteps: 10, GSDE: true},
		"every negative": {Method: PPO, TotalSteps: 10, GSDE: true, SDEEvery: -2},
		"every alone":    {Method: PPO, TotalSteps: 10, SDEEvery: 4},
		"log std alone":  {Method: PPO, TotalSteps: 10, SDELogStd: -1},
		"log std high":   {Method: PPO, TotalSteps: 10, GSDE: true, SDELogStd: 5},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	cart, _ := envs.NewCartPole(nil)
	if _, err := Train(context.Background(), cart, Config{Method: PPO, TotalSteps: 10, GSDE: true}, nil); err == nil || !strings.Contains(err.Error(), "Box") {
		t.Errorf("GSDE on discrete actions: %v", err)
	}
}

func gsdeConfig(seed uint64) Config {
	c := smallConfig(PPO, seed)
	c.GSDE, c.SDEEvery = true, 16
	return c
}

// With SDEEvery −1 the noise is drawn once per rollout.
func TestGSDEOncePerRollout(t *testing.T) {
	cfg := gsdeConfig(8)
	cfg.SDEEvery = -1
	p, _ := envs.NewPendulum(nil)
	res, err := Train(context.Background(), p, cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if res.SDELogStd == nil {
		t.Fatal("no log deviations")
	}
}

// A run with GSDE is reproducible, learns log deviations and resumes from a
// checkpoint into the same run.
func TestGSDETrainsAndResumes(t *testing.T) {
	cfg := gsdeConfig(6)
	p, _ := envs.NewPendulum(nil)
	want, cps := trainWithCheckpoints(t, p, cfg, 4)
	if len(want.SDELogStd) != 16 || len(want.SDELogStd[0]) != 1 {
		t.Fatalf("log deviations %d×%d, want 16×1", len(want.SDELogStd), len(want.SDELogStd[0]))
	}
	moved := false
	for _, row := range want.SDELogStd {
		if row[0] != -2 {
			moved = true
		}
	}
	if !moved {
		t.Fatal("the log deviations did not change")
	}
	if want.Actor.OutputSize() != 1 {
		t.Fatalf("actor has %d outputs, want the mean only", want.Actor.OutputSize())
	}
	p2, _ := envs.NewPendulum(nil)
	again, err := Train(context.Background(), p2, cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	requireSameRun(t, want, again, [][]float64{{1, 0, 0}, {0.3, -0.9, 2}})
	p3, _ := envs.NewPendulum(nil)
	got, err := Resume(context.Background(), p3, cfg, roundTrip(t, cps[0]), nil)
	if err != nil {
		t.Fatal(err)
	}
	requireSameRun(t, want, got, [][]float64{{1, 0, 0}, {0.3, -0.9, 2}})
	for i := range want.SDELogStd {
		if want.SDELogStd[i][0] != got.SDELogStd[i][0] {
			t.Fatalf("log deviation %d: %v and %v", i, want.SDELogStd[i][0], got.SDELogStd[i][0])
		}
	}

	// A checkpoint with GSDE does not resume without it, and the other way round.
	plain := cfg
	plain.GSDE, plain.SDEEvery = false, 0
	p4, _ := envs.NewPendulum(nil)
	if _, err := Resume(context.Background(), p4, plain, roundTrip(t, cps[0]), nil); err == nil {
		t.Error("a GSDE checkpoint resumed without GSDE")
	}
	_, plainCps := trainWithCheckpoints(t, p4, plain, 4)
	if _, err := Resume(context.Background(), p4, cfg, roundTrip(t, plainCps[0]), nil); err == nil {
		t.Error("a checkpoint without GSDE resumed with it")
	}
}

// A stored noise state that does not fit the actor is rejected.
func TestRestoreSDERejectsBadState(t *testing.T) {
	good := newSDE(2, 1, -2).file()
	if _, err := restoreSDE(good, 2, 1); err != nil {
		t.Fatalf("good state: %v", err)
	}
	short := newSDE(2, 1, -2).file()
	short.LogSigma = short.LogSigma[:1]
	nan := newSDE(2, 1, -2).file()
	nan.LogSigma[0] = math.NaN()
	for name, f := range map[string]*sdeFile{"short": short, "not finite": nan, "other shape": newSDE(3, 1, -2).file()} {
		if _, err := restoreSDE(f, 2, 1); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	// An actor without a hidden layer cannot carry the noise.
	cfg := gsdeConfig(7)
	p, _ := envs.NewPendulum(nil)
	_, cps := trainWithCheckpoints(t, p, cfg, 4)
	flat, err := nn.New(nn.Config{Inputs: 3, Outputs: 1, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := restoreGSDE(cfg, cps[0], flat, 1); err == nil {
		t.Error("an actor without a hidden layer was accepted")
	}
	var buf bytes.Buffer
	if err := cps[0].Write(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"sde"`) {
		t.Error("the checkpoint does not store the noise state")
	}
}
