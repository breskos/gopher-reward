package pg

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/rollout"
)

// trpoFixture returns an actor (discrete with two actions, or Gaussian with one
// dimension), a rollout of random steps taken by it, and the old outputs.
func trpoFixture(t *testing.T, gaussian bool) (*nn.Network, *polHead, [][]float64) {
	t.Helper()
	rng := rand.New(rand.NewPCG(7, 8))
	const n = 40
	var (
		actor *nn.Network
		err   error
		dim   int
	)
	if gaussian {
		dim = 1
		actor, err = newGaussianActor(3, 1, []int{4}, rng)
	} else {
		actor, err = newActor(3, 2, []int{4}, rng)
	}
	if err != nil {
		t.Fatal(err)
	}
	steps := make([]rollout.Step, n)
	adv := make([]float64, n)
	oldY := make([][]float64, n)
	for i := range steps {
		obs := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		y, err := actor.Predict(obs)
		if err != nil {
			t.Fatal(err)
		}
		oldY[i] = append([]float64(nil), y...)
		st := rollout.Step{Obs: obs}
		if gaussian {
			v := []float64{y[0] + math.Exp(clampLogStd(y[1]))*rng.NormFloat64()}
			st.Vector = v
			st.LogProb = gaussianLogp(y, v, 1)
		} else {
			a := rng.IntN(2)
			st.Action = a
			st.LogProb = logp(y, a)
		}
		steps[i] = st
		adv[i] = rng.NormFloat64()
	}
	return actor, &polHead{steps: steps, adv: adv, method: TRPO, eps: 0.2, dim: dim}, oldY
}

func observations(h *polHead) [][]float64 {
	xs := make([][]float64, len(h.steps))
	for i, s := range h.steps {
		xs[i] = s.Obs
	}
	return xs
}

// numeric returns the central difference of f with respect to every parameter of p.
func numeric(f func(p []float64) float64, p []float64) []float64 {
	const eps = 1e-5
	out := make([]float64, len(p))
	q := append([]float64(nil), p...)
	for j := range p {
		q[j] = p[j] + eps
		up := f(q)
		q[j] = p[j] - eps
		down := f(q)
		q[j] = p[j]
		out[j] = (up - down) / (2 * eps)
	}
	return out
}

func assertClose(t *testing.T, name string, got, want []float64) {
	t.Helper()
	for j := range got {
		if math.Abs(got[j]-want[j]) > 1e-4*math.Max(1, math.Abs(want[j])) {
			t.Fatalf("%s[%d] = %g, want %g", name, j, got[j], want[j])
		}
	}
}

// The gradient of the surrogate loss, as the network computes it, matches the
// finite differences of the loss, for a discrete and a Gaussian policy.
func TestTRPOSurrogateGradientMatchesFiniteDifferences(t *testing.T) {
	for _, gaussian := range []bool{false, true} {
		actor, h, oldY := trpoFixture(t, gaussian)
		xs := observations(h)
		theta := params(actor)
		g, err := meanGradient(actor.Clone(), theta, xs, func(i int, y, dz []float64) float64 {
			return h.grad(i, y, dz, 0)
		})
		if err != nil {
			t.Fatal(err)
		}
		trial := actor.Clone()
		want := numeric(func(p []float64) float64 {
			loss, _, err := surrogateAt(trial, p, xs, h, oldY)
			if err != nil {
				t.Fatal(err)
			}
			return loss
		}, theta)
		assertClose(t, "surrogate", g, want)
	}
}

// The gradient of the KL divergence matches the finite differences away from
// the old parameters, where it is zero, for a discrete and a Gaussian policy.
func TestTRPOKLGradientMatchesFiniteDifferences(t *testing.T) {
	for _, gaussian := range []bool{false, true} {
		actor, h, oldY := trpoFixture(t, gaussian)
		xs := observations(h)
		theta := params(actor)
		moved := append([]float64(nil), theta...)
		for j := range moved {
			moved[j] += 0.05 * math.Sin(float64(j))
		}
		g, err := meanGradient(actor.Clone(), moved, xs, func(i int, y, dz []float64) float64 {
			return h.klAt(i, oldY[i], y, dz)
		})
		if err != nil {
			t.Fatal(err)
		}
		trial := actor.Clone()
		want := numeric(func(p []float64) float64 {
			_, kl, err := surrogateAt(trial, p, xs, h, oldY)
			if err != nil {
				t.Fatal(err)
			}
			return kl
		}, moved)
		assertClose(t, "kl", g, want)
		if _, kl0, err := surrogateAt(actor.Clone(), theta, xs, h, oldY); err != nil || kl0 > 1e-12 {
			t.Fatalf("the KL divergence at the old parameters is %g (err %v), want 0", kl0, err)
		}
	}
}

// The conjugate gradient solves a symmetric positive definite system.
func TestConjugateGradientSolvesTheSystem(t *testing.T) {
	a := [][]float64{{4, 1, 0}, {1, 3, 1}, {0, 1, 2}}
	b := []float64{1, 2, 3}
	mul := func(v []float64) ([]float64, error) {
		out := make([]float64, len(v))
		for i := range a {
			for j := range v {
				out[i] += a[i][j] * v[j]
			}
		}
		return out, nil
	}
	x, err := conjugateGradient(mul, b, 10)
	if err != nil {
		t.Fatal(err)
	}
	ax, _ := mul(x)
	assertClose(t, "A x", ax, b)
}

// params and setParams round-trip every weight and bias.
func TestParamsRoundTrip(t *testing.T) {
	actor, _, _ := trpoFixture(t, false)
	p := params(actor)
	q := make([]float64, len(p))
	for j := range q {
		q[j] = float64(j) / 10
	}
	setParams(actor, q)
	assertClose(t, "params", params(actor), q)
	setParams(actor, p)
	assertClose(t, "restored", params(actor), p)
}

// trpoCritic returns a critic and a step for the critic fit of the tests.
func trpoCritic(t *testing.T, rate float64) (*nn.Network, nn.Step, *rand.Rand) {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	critic, err := newCritic(3, []int{4}, rng)
	if err != nil {
		t.Fatal(err)
	}
	return critic, nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: rate, Rand: rng}, rng
}

// trpoUpdate reports the failures of its parts and does nothing when the
// advantages are zero.
func TestTRPOUpdateReportsItsFailures(t *testing.T) {
	cfg := Config{Method: TRPO, MaxKL: 0.01, Epochs: 2, MiniBatch: 8}
	returns := make([]float64, 40)
	for i := range returns {
		returns[i] = 0.5
	}

	actor, h, _ := trpoFixture(t, false)
	critic, step, rng := trpoCritic(t, 3e-4)
	if _, _, epochs, err := trpoUpdate(cfg, 0.01, h, returns, actor, critic, step, rng); err != nil || epochs != cfg.Epochs {
		t.Fatalf("a finite update: epochs %d, error %v", epochs, err)
	}

	// A non-finite actor makes the policy gradient non-finite.
	actor, h, _ = trpoFixture(t, false)
	nan := make([]float64, len(params(actor)))
	for j := range nan {
		nan[j] = math.NaN()
	}
	setParams(actor, nan)
	if _, _, _, err := trpoUpdate(cfg, 0.01, h, returns, actor, critic, step, rng); err == nil {
		t.Error("a non-finite actor is accepted")
	}

	// Zero advantages without entropy give a zero gradient: no step is taken, and
	// the KL divergence of the update is zero.
	actor, h, _ = trpoFixture(t, false)
	for i := range h.adv {
		h.adv[i] = 0
	}
	before := params(actor)
	if _, kl, _, err := trpoUpdate(cfg, 0, h, returns, actor, critic, step, rng); err != nil || kl != 0 {
		t.Fatalf("zero advantages: KL %g, error %v", kl, err)
	}
	assertClose(t, "unchanged actor", params(actor), before)

	// A critic with an enormous learning rate diverges in its fit.
	actor, h, _ = trpoFixture(t, false)
	diverging, divergingStep, rng2 := trpoCritic(t, 1e300)
	if _, _, _, err := trpoUpdate(cfg, 0.01, h, returns, actor, diverging, divergingStep, rng2); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("a diverging critic: error %v, want a non-finite error", err)
	}
}

// The Fisher product is zero for a zero vector, and fails with the failure of the gradient.
func TestFisherVectorReportsItsFailures(t *testing.T) {
	actor, h, oldY := trpoFixture(t, false)
	xs := observations(h)
	theta := params(actor)
	kl0, err := meanGradient(actor.Clone(), theta, xs, func(i int, y, dz []float64) float64 {
		return h.klAt(i, oldY[i], y, dz)
	})
	if err != nil {
		t.Fatal(err)
	}
	zero, err := fisherVector(actor.Clone(), theta, make([]float64, len(theta)), xs, h, oldY, kl0)
	if err != nil {
		t.Fatal(err)
	}
	for j, v := range zero {
		if v != 0 {
			t.Fatalf("F·0 has entry %d = %g", j, v)
		}
	}

	nanNet := actor.Clone()
	nan := make([]float64, len(theta))
	for j := range nan {
		nan[j] = math.NaN()
	}
	setParams(nanNet, nan)
	v := make([]float64, len(theta))
	v[0] = 1
	if _, err := fisherVector(nanNet, nan, v, xs, h, oldY, kl0); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("a non-finite network: error %v, want a non-finite error", err)
	}
}

// The conjugate gradient returns the error of its operator, and stops at a
// direction without positive curvature.
func TestConjugateGradientStopsOnFailureAndCurvature(t *testing.T) {
	b := []float64{1, 2}
	failing := errors.New("operator failed")
	if _, err := conjugateGradient(func([]float64) ([]float64, error) { return nil, failing }, b, 5); !errors.Is(err, failing) {
		t.Errorf("error %v, want the operator's error", err)
	}
	negative := func(v []float64) ([]float64, error) {
		out := make([]float64, len(v))
		for j := range v {
			out[j] = -v[j]
		}
		return out, nil
	}
	x, err := conjugateGradient(negative, b, 5)
	if err != nil {
		t.Fatal(err)
	}
	assertClose(t, "x", x, []float64{0, 0})
}
