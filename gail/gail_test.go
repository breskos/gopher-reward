package gail

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/pg"
)

var (
	errReset = errors.New("reset failed")
	errStep  = errors.New("step failed")
)

// faultEnv wraps an environment and fails its reset, or its step after failAt steps.
type faultEnv struct {
	env.Env
	resetFails bool
	failAt     int
	steps      int
}

func (f *faultEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if f.resetFails {
		return nil, errReset
	}
	return f.Env.Reset(rng)
}

func (f *faultEnv) Step(a []float64) (env.Step, error) {
	f.steps++
	if f.failAt > 0 && f.steps >= f.failAt {
		return env.Step{}, errStep
	}
	return f.Env.Step(a)
}

// endless never ends its episodes, whatever the environment does.
type endless struct{ env.Env }

func (e endless) Step(a []float64) (env.Step, error) {
	st, err := e.Env.Step(a)
	st.Terminated, st.Truncated = false, false
	return st, err
}

func pendulum(t *testing.T) env.Env {
	t.Helper()
	p, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// demonstrations returns n pairs of a fixed action for the pendulum.
func demonstrations(n int) Demonstrations {
	var d Demonstrations
	for i := 0; i < n; i++ {
		d.Observations = append(d.Observations, []float64{1, 0, float64(i) / float64(n)})
		d.Actions = append(d.Actions, []float64{0.5})
	}
	return d
}

func shortPolicy() pg.Config {
	return pg.Config{Method: pg.TRPO, TotalSteps: 2048, Rollout: 1024, Seed: 1, Hidden: []int{4}}
}

func TestSoftplusAndSigmoidAreStable(t *testing.T) {
	if got := softplus(0); math.Abs(got-math.Ln2) > 1e-12 {
		t.Errorf("softplus(0) = %g", got)
	}
	if got := softplus(800); math.IsInf(got, 0) || math.Abs(got-800) > 1e-9 {
		t.Errorf("softplus(800) = %g", got)
	}
	if got := softplus(-800); got != 0 {
		t.Errorf("softplus(-800) = %g", got)
	}
	// −log(1 − σ(z)) is softplus(z): the reward matches the discriminator.
	for _, z := range []float64{-3, -0.5, 0.5, 3} {
		want := -math.Log(1 - sigmoid(z))
		if math.Abs(softplus(z)-want) > 1e-12 {
			t.Errorf("z = %g: softplus %g, −log(1−σ) %g", z, softplus(z), want)
		}
	}
	for _, z := range []float64{-1000, 1000} {
		if s := sigmoid(z); math.IsNaN(s) || s < 0 || s > 1 {
			t.Errorf("sigmoid(%g) = %g", z, s)
		}
	}
}

func TestDefaultsAndValidation(t *testing.T) {
	cfg, err := Config{}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.Hidden) != 1 || cfg.Hidden[0] != 16 || cfg.DiscriminatorRate != 1e-3 || cfg.DiscriminatorSteps != 10 {
		t.Fatalf("defaults %+v", cfg)
	}
	for name, c := range map[string]Config{
		"rate zero":      {DiscriminatorRate: -1},
		"rate inf":       {DiscriminatorRate: math.Inf(1)},
		"rate nan":       {DiscriminatorRate: math.NaN()},
		"steps negative": {DiscriminatorSteps: -1},
	} {
		if _, err := c.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if (Demonstrations{}).Len() != 0 || demonstrations(3).Len() != 3 {
		t.Error("Len counts the pairs wrongly")
	}
}

func TestCollectRecordsEveryPairOfEachEpisode(t *testing.T) {
	ctx := context.Background()
	d, err := Collect(ctx, pendulum(t), func([]float64) []float64 { return []float64{0} }, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if d.Len() != 2*200 || len(d.Actions) != d.Len() {
		t.Fatalf("%d pairs and %d actions, want %d", d.Len(), len(d.Actions), 2*200)
	}
	if d.Actions[0][0] != 0 || len(d.Observations[0]) != 3 {
		t.Fatalf("first pair %v %v", d.Observations[0], d.Actions[0])
	}
}

func TestCollectReportsItsFailures(t *testing.T) {
	ctx := context.Background()
	policy := func([]float64) []float64 { return []float64{0} }
	if _, err := Collect(ctx, pendulum(t), policy, 0, 1); err == nil {
		t.Error("zero episodes accepted")
	}
	if _, err := Collect(ctx, &faultEnv{Env: pendulum(t), resetFails: true}, policy, 1, 1); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v", err)
	}
	if _, err := Collect(ctx, &faultEnv{Env: pendulum(t), failAt: 5}, policy, 1, 1); !errors.Is(err, errStep) {
		t.Errorf("step: error %v", err)
	}
	if _, err := Collect(ctx, endless{pendulum(t)}, policy, 1, 1); err == nil {
		t.Error("an episode that never ends was accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Collect(cancelled, pendulum(t), policy, 1, 1); !errors.Is(err, context.Canceled) {
		t.Errorf("cancellation: error %v", err)
	}
}

func TestTrainRejectsBadInput(t *testing.T) {
	ctx := context.Background()
	good := demonstrations(4)
	if _, err := Train(ctx, nil, good, Config{Policy: shortPolicy()}, nil); err == nil {
		t.Error("no environment: accepted")
	}
	if _, err := Train(ctx, pendulum(t), Demonstrations{}, Config{Policy: shortPolicy()}, nil); err == nil {
		t.Error("no demonstrations: accepted")
	}
	mismatched := Demonstrations{Observations: good.Observations, Actions: good.Actions[:2]}
	if _, err := Train(ctx, pendulum(t), mismatched, Config{Policy: shortPolicy()}, nil); err == nil {
		t.Error("unequal counts: accepted")
	}
	wrong := Demonstrations{Observations: [][]float64{{1, 0}}, Actions: [][]float64{{0.5}}}
	if _, err := Train(ctx, pendulum(t), wrong, Config{Policy: shortPolicy()}, nil); err == nil {
		t.Error("a demonstration of the wrong size: accepted")
	}
	if _, err := Train(ctx, pendulum(t), good, Config{Policy: shortPolicy(), DiscriminatorRate: -1}, nil); err == nil {
		t.Error("bad discriminator rate: accepted")
	}
	if _, err := Train(ctx, pendulum(t), good, Config{Policy: shortPolicy(), Hidden: []int{0}}, nil); err == nil {
		t.Error("an empty hidden layer of the discriminator: accepted")
	}
	if _, err := Train(ctx, pendulum(t), good, Config{}, nil); err == nil {
		t.Error("a policy without a method: accepted")
	}
}

func TestTrainReportsItsFailures(t *testing.T) {
	ctx := context.Background()
	demos := demonstrations(4)
	if _, err := Train(ctx, &faultEnv{Env: pendulum(t), resetFails: true}, demos, Config{Policy: shortPolicy()}, nil); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v", err)
	}
	if _, err := Train(ctx, &faultEnv{Env: pendulum(t), failAt: 10}, demos, Config{Policy: shortPolicy()}, nil); !errors.Is(err, errStep) {
		t.Errorf("step: error %v", err)
	}
	// A discriminator with an enormous learning rate diverges on its first update.
	diverge := Config{Policy: shortPolicy(), DiscriminatorRate: 1e300}
	if _, err := Train(ctx, pendulum(t), demos, diverge, nil); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("a diverging discriminator: error %v, want a non-finite error", err)
	}
}

func TestTrainRunsAndReportsEachRollout(t *testing.T) {
	var got []pg.Iteration
	res, err := Train(context.Background(), pendulum(t), demonstrations(4), Config{
		Policy: shortPolicy(), Hidden: []int{4}, Seed: 2,
	}, func(it pg.Iteration) { got = append(got, it) })
	if err != nil {
		t.Fatal(err)
	}
	if res == nil || res.Actor == nil {
		t.Fatal("no policy")
	}
	if len(got) != 2 {
		t.Fatalf("%d rollouts reported, want 2", len(got))
	}
}

func TestImitationRewardIsPositiveAndRecordsPairs(t *testing.T) {
	disc, err := newDiscriminator(4, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	im := newImitation(pendulum(t), disc, demonstrations(3), Config{DiscriminatorRate: 1e-3, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
	obs, err := im.Reset(rand.New(rand.NewPCG(3, 3)))
	if err != nil {
		t.Fatal(err)
	}
	st, err := im.Step([]float64{0.5})
	if err != nil {
		t.Fatal(err)
	}
	if !(st.Reward > 0) {
		t.Errorf("reward %g, want positive", st.Reward)
	}
	if len(im.agentX) != 1 || len(im.agentX[0]) != len(obs)+1 {
		t.Fatalf("recorded pairs %v", im.agentX)
	}
}

func TestImitationReportsItsFailures(t *testing.T) {
	disc, err := newDiscriminator(4, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	im := newImitation(&faultEnv{Env: pendulum(t), resetFails: true}, disc, demonstrations(3), Config{DiscriminatorRate: 1e-3, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
	if _, err := im.Reset(rand.New(rand.NewPCG(3, 3))); !errors.Is(err, errReset) {
		t.Errorf("reset: error %v", err)
	}

	im = newImitation(&faultEnv{Env: pendulum(t), failAt: 1}, disc, demonstrations(3), Config{DiscriminatorRate: 1e-3, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
	if _, err := im.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	if _, err := im.Step([]float64{0}); !errors.Is(err, errStep) {
		t.Errorf("step: error %v", err)
	}

	// A discriminator of the wrong input size cannot score the pair.
	wrong, err := newDiscriminator(2, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	im = newImitation(pendulum(t), wrong, demonstrations(3), Config{DiscriminatorRate: 1e-3, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
	if _, err := im.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	if _, err := im.Step([]float64{0}); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("discriminator: error %v, want %v", err, nn.ErrDimension)
	}

	// A stored failure stops the next step.
	im.err = errStep
	if _, err := im.Step([]float64{0}); !errors.Is(err, errStep) {
		t.Errorf("stored error: %v", err)
	}
}

func TestUpdateWithoutPairsOrAfterFailureDoesNothing(t *testing.T) {
	disc, err := newDiscriminator(4, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	before := append([]float64(nil), params(disc)...)
	im := newImitation(pendulum(t), disc, demonstrations(3), Config{DiscriminatorRate: 1e-3, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
	im.update()
	after := params(disc)
	for j := range before {
		if before[j] != after[j] {
			t.Fatal("the discriminator changed with no pairs")
		}
	}
	im.err = errStep
	im.agentX = [][]float64{{1, 2, 3, 4}}
	im.update()
	if len(im.agentX) != 0 {
		t.Error("the pairs were not cleared after a failure")
	}
}

func params(n *nn.Network) []float64 {
	var out []float64
	for _, l := range n.Layers {
		out = append(out, l.Weights...)
		out = append(out, l.Biases...)
	}
	return out
}

// The discriminator keeps one Adam optimizer across its updates: two updates
// with the optimizer carried over must differ from the same two updates with a
// new optimizer before the second one. With a new optimizer for every step,
// Adam's moments are lost and both runs end on the same parameters.
func TestDiscriminatorKeepsItsOptimizer(t *testing.T) {
	pairs := [][]float64{{1, 0, 0.5, 1.5}, {0.9, 0.4, -1, -0.5}, {0.2, 0.98, 2, 0.3}, {-0.5, 0.86, -3, 1}}
	run := func(fresh bool) []float64 {
		disc, err := newDiscriminator(4, []int{4}, rand.New(rand.NewPCG(1, 1)))
		if err != nil {
			t.Fatal(err)
		}
		im := newImitation(pendulum(t), disc, demonstrations(3), Config{DiscriminatorRate: 1e-2, DiscriminatorSteps: 1}, rand.New(rand.NewPCG(2, 2)))
		for u := range 2 {
			if u == 1 && fresh {
				im.step.Optimizer = nn.DefaultAdam()
			}
			im.agentX = append(im.agentX[:0], pairs...)
			im.update()
			if im.err != nil {
				t.Fatal(im.err)
			}
		}
		var p []float64
		for _, l := range disc.Layers {
			p = append(p, l.Weights...)
			p = append(p, l.Biases...)
		}
		return p
	}
	if kept, reset := run(false), run(true); slices.Equal(kept, reset) {
		t.Fatal("the second update ignored the optimizer's moments: each step starts a new optimizer")
	}
}
