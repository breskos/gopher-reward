package async

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
)

// gaussianGrad is the derivative of its loss: a finite difference in every
// output agrees, inside the bounds of the log standard deviation; outside them
// the clamped output gets no gradient.
func TestGaussianGradMatchesTheLoss(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	y := []float64{0.3, -0.5, -0.2, 0.4}
	a := sampleGaussian(rng, y)
	dz := make([]float64, len(y))
	gaussianGrad(y, a, 1.7, 0.05, dz)
	loss := func(y []float64) float64 {
		return gaussianGrad(y, a, 1.7, 0.05, make([]float64, len(y)))
	}
	const h = 1e-6
	for i := range y {
		yp := append([]float64(nil), y...)
		ym := append([]float64(nil), y...)
		yp[i] += h
		ym[i] -= h
		if num := (loss(yp) - loss(ym)) / (2 * h); math.Abs(num-dz[i]) > 1e-6 {
			t.Fatalf("output %d: gradient %g, finite difference %g", i, dz[i], num)
		}
	}
	clamped := []float64{0, logStdMax + 1}
	dz = []float64{9, 9} // the network reuses dz between samples
	gaussianGrad(clamped, []float64{0.5}, 1, 0.1, dz)
	if dz[1] != 0 {
		t.Fatalf("a clamped log standard deviation got the gradient %g", dz[1])
	}
}

// The density of the samples is the Gaussian's: the mean and the standard
// deviation of many samples match, and the log-density of the mean is the
// maximum.
func TestSampleGaussianMatchesItsDensity(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	y := []float64{1.5, math.Log(0.5)}
	var sum, sq float64
	const n = 20_000
	for range n {
		a := sampleGaussian(rng, y)[0]
		sum += a
		sq += a * a
	}
	mean := sum / n
	sd := math.Sqrt(sq/n - mean*mean)
	if math.Abs(mean-1.5) > 0.02 || math.Abs(sd-0.5) > 0.02 {
		t.Fatalf("mean %.3f and deviation %.3f, want 1.5 and 0.5", mean, sd)
	}
	if gaussianLogp(y, []float64{1.5}) <= gaussianLogp(y, []float64{1.6}) {
		t.Fatal("the mean is not the most likely action")
	}
	want := -math.Log(0.5) - 0.5*log2Pi
	if got := gaussianLogp(y, []float64{1.5}); math.Abs(got-want) > 1e-12 {
		t.Fatalf("log-density at the mean %g, want %g", got, want)
	}
}

// A run on a box trains a Gaussian actor: two outputs per dimension, actions
// clipped to the box, and the policy gives the clipped mean.
func TestTrainOnABox(t *testing.T) {
	pendulum := func() (env.Env, error) { return envs.NewPendulum(nil) }
	res, err := Train(context.Background(), pendulum, Config{TotalSteps: 2_000, Actors: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != 2_000 || res.Updates == 0 || res.Actor.OutputSize() != 2 {
		t.Fatalf("%d steps, %d updates, %d actor outputs", res.Steps, res.Updates, res.Actor.OutputSize())
	}
	pol := res.Policy()
	e, _ := envs.NewPendulum(nil)
	box := e.ActionSpace()
	for _, obs := range [][]float64{{1, 0, 0}, {0, 1, 5}, {-1, 0, -8}} {
		a := pol(obs)
		if len(a) != 1 || !box.Contains(a) {
			t.Fatalf("action %v for %v is not in the box", a, obs)
		}
	}
	if a := pol([]float64{0}); len(a) != 1 || a[0] != 0 {
		t.Fatalf("an observation of the wrong size gave %v, want zeros", a)
	}
}

// track is a continuous task a policy that sees the observation can solve: the
// observation is a target in [−1, 1], drawn anew every step, the action should
// match it, and the reward is −(a − target)². An episode has 20 steps. Always
// answering 0 scores about −6.7 an episode, the best policy 0.
type track struct {
	rng    *rand.Rand
	target float64
	steps  int
}

func (*track) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{-1}, []float64{1})
	return b
}
func (*track) ActionSpace() space.Space {
	b, _ := space.NewBox([]float64{-2}, []float64{2})
	return b
}
func (e *track) Reset(rng *rand.Rand) ([]float64, error) {
	e.rng, e.steps = rng, 0
	e.target = 2*rng.Float64() - 1
	return []float64{e.target}, nil
}
func (e *track) Step(a []float64) (env.Step, error) {
	d := a[0] - e.target
	e.steps++
	e.target = 2*e.rng.Float64() - 1
	return env.Step{Observation: []float64{e.target}, Reward: -d * d, Truncated: e.steps == 20}, nil
}

// The Gaussian actor learns the tracking task: the mean action of the trained
// policy scores far better than answering 0 (development seed 1).
func TestContinuousActorLearnsToTrack(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	res, err := Train(context.Background(), func() (env.Env, error) { return &track{}, nil }, Config{TotalSteps: 60_000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	sum, err := eval.Run(context.Background(), &track{}, res.Policy(), eval.Config{Episodes: 100, Seed: 7})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("mean return %.3f (answering 0: about −6.7)", sum.MeanReturn)
	if sum.MeanReturn < -0.5 {
		t.Fatalf("mean return %.3f, want at least −0.5", sum.MeanReturn)
	}
}
