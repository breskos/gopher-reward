package env

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/space"
)

// counter is a test environment: the observation is the step count, the reward
// is 1 per step, and it terminates after `ends` steps (never if 0).
type counter struct {
	obs   space.Space
	ends  int
	steps int
	ready bool
}

func newCounter(t *testing.T, ends int) *counter {
	t.Helper()
	obs, err := space.NewBox([]float64{0}, []float64{1000})
	if err != nil {
		t.Fatal(err)
	}
	return &counter{obs: obs, ends: ends}
}

func (c *counter) ObservationSpace() space.Space { return c.obs }
func (c *counter) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(1)
	return d
}

func (c *counter) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, ErrNilRand
	}
	c.steps, c.ready = 0, true
	return []float64{0}, nil
}

func (c *counter) Step(action []float64) (Step, error) {
	if !c.ready {
		return Step{}, ErrNotReset
	}
	c.steps++
	return Step{
		Observation: []float64{float64(c.steps)},
		Reward:      1,
		Terminated:  c.ends > 0 && c.steps >= c.ends,
	}, nil
}

func TestStepDone(t *testing.T) {
	if (Step{}).Done() {
		t.Error("empty Step reports Done")
	}
	if !(Step{Terminated: true}).Done() || !(Step{Truncated: true}).Done() {
		t.Error("Terminated or Truncated must be Done")
	}
}

func TestTimeLimitTruncates(t *testing.T) {
	e, err := TimeLimit(newCounter(t, 0), 3)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	if _, err := e.Reset(rng); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= 3; i++ {
		st, err := e.Step([]float64{0})
		if err != nil {
			t.Fatal(err)
		}
		if want := i == 3; st.Truncated != want {
			t.Fatalf("step %d: Truncated = %v, want %v", i, st.Truncated, want)
		}
	}
	// A new episode starts counting from zero again.
	if _, err := e.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if st, _ := e.Step([]float64{0}); st.Truncated {
		t.Fatal("step counter was not reset")
	}
}

func TestTimeLimitDoesNotTruncateTerminated(t *testing.T) {
	e, err := TimeLimit(newCounter(t, 2), 2)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = e.Reset(rand.New(rand.NewPCG(1, 1)))
	_, _ = e.Step([]float64{0})
	st, _ := e.Step([]float64{0})
	if !st.Terminated || st.Truncated {
		t.Fatalf("Terminated, Truncated = %v, %v; want true, false", st.Terminated, st.Truncated)
	}
}

func TestTimeLimitValidation(t *testing.T) {
	if _, err := TimeLimit(nil, 1); err == nil {
		t.Error("TimeLimit(nil) returned no error")
	}
	if _, err := TimeLimit(newCounter(t, 0), 0); err == nil {
		t.Error("TimeLimit with 0 steps returned no error")
	}
}

func TestTimeLimitPropagatesErrors(t *testing.T) {
	e, _ := TimeLimit(newCounter(t, 0), 5)
	if _, err := e.Step([]float64{0}); !errors.Is(err, ErrNotReset) {
		t.Fatalf("Step before Reset: error = %v, want ErrNotReset", err)
	}
	if _, err := e.Reset(nil); !errors.Is(err, ErrNilRand) {
		t.Fatalf("Reset(nil): error = %v, want ErrNilRand", err)
	}
	if e.ObservationSpace() == nil || e.ActionSpace() == nil {
		t.Fatal("spaces not forwarded")
	}
}

func TestScaleObservation(t *testing.T) {
	inner := newCounter(t, 0)
	e, err := ScaleObservation(inner)
	if err != nil {
		t.Fatal(err)
	}
	box, ok := e.ObservationSpace().(space.Box)
	if !ok || !box.Contains([]float64{-1}) || !box.Contains([]float64{1}) || box.Contains([]float64{1.5}) {
		t.Fatalf("observation space is not [-1, 1]: %v", e.ObservationSpace())
	}

	obs, err := e.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	if obs[0] != -1 { // inner 0 is the lower bound
		t.Fatalf("Reset observation = %v, want -1", obs)
	}
	st, _ := e.Step([]float64{0})
	want := 2*1.0/1000 - 1
	if math.Abs(st.Observation[0]-want) > 1e-12 {
		t.Fatalf("Step observation = %v, want %v", st.Observation, want)
	}
	if _, err := e.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
}

func TestScaleObservationClipsAndDegenerate(t *testing.T) {
	obs, _ := space.NewBox([]float64{0, 5}, []float64{10, 5})
	inner := &fixedObs{obs: obs, value: []float64{20, 5}}
	e, err := ScaleObservation(inner)
	if err != nil {
		t.Fatal(err)
	}
	v, _ := e.Reset(rand.New(rand.NewPCG(1, 1)))
	if v[0] != 1 || v[1] != 0 {
		t.Fatalf("scaled = %v, want [1 0]", v)
	}
	inner.value = []float64{-3, 5}
	v, _ = e.Reset(rand.New(rand.NewPCG(1, 1)))
	if v[0] != -1 {
		t.Fatalf("scaled below the bounds = %v, want -1", v[0])
	}
}

func TestScaleObservationRequiresBox(t *testing.T) {
	d, _ := space.NewDiscrete(3)
	if _, err := ScaleObservation(&fixedObs{obs: d}); err == nil {
		t.Fatal("ScaleObservation accepted a discrete observation space")
	}
	if _, err := ScaleObservation(nil); err == nil {
		t.Fatal("ScaleObservation(nil) returned no error")
	}
}

func TestScaleObservationStepError(t *testing.T) {
	obs, _ := space.NewBox([]float64{0}, []float64{1})
	e, _ := ScaleObservation(&fixedObs{obs: obs})
	if _, err := e.Step([]float64{0}); !errors.Is(err, ErrNotReset) {
		t.Fatalf("error = %v, want ErrNotReset", err)
	}
	if _, err := e.Reset(nil); err == nil {
		t.Fatal("Reset(nil) returned no error")
	}
	if e.ActionSpace() == nil {
		t.Fatal("action space not forwarded")
	}
}

func TestScaleReward(t *testing.T) {
	e, err := ScaleReward(newCounter(t, 0), -0.5)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = e.Reset(rand.New(rand.NewPCG(1, 1)))
	st, err := e.Step([]float64{0})
	if err != nil || st.Reward != -0.5 {
		t.Fatalf("reward = %v, %v; want -0.5", st.Reward, err)
	}
	if e.ObservationSpace() == nil || e.ActionSpace() == nil {
		t.Fatal("spaces not forwarded")
	}
	if _, err := e.Reset(nil); !errors.Is(err, ErrNilRand) {
		t.Fatalf("error = %v", err)
	}
	if _, err := e.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
	if _, err := ScaleReward(newCounter(t, 0), 2); err != nil {
		t.Fatal(err)
	}
}

func TestScaleRewardValidation(t *testing.T) {
	for _, f := range []float64{0, math.NaN(), math.Inf(1)} {
		if _, err := ScaleReward(newCounter(t, 0), f); err == nil {
			t.Errorf("ScaleReward(%v) returned no error", f)
		}
	}
	if _, err := ScaleReward(nil, 1); err == nil {
		t.Error("ScaleReward(nil) returned no error")
	}
}

// fixedObs reports a fixed observation space and a fixed observation.
type fixedObs struct {
	obs   space.Space
	value []float64
}

func (f *fixedObs) ObservationSpace() space.Space { return f.obs }
func (f *fixedObs) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(1)
	return d
}
func (f *fixedObs) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, ErrNilRand
	}
	return append([]float64(nil), f.value...), nil
}
func (f *fixedObs) Step(action []float64) (Step, error) {
	return Step{}, ErrNotReset
}
