package async

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

func TestConfigChecks(t *testing.T) {
	c, err := Config{TotalSteps: 10}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.Actors != 4 || c.Unroll != 32 || c.Batch != 4 || c.QueueSize != 8 || c.RhoBar != 1 || c.CBar != 1 || len(c.Hidden) != 2 {
		t.Errorf("defaults %+v", c)
	}
	if c, _ := (Config{TotalSteps: 1, EntropyCoef: -1}).withDefaults(); c.EntropyCoef != 0 {
		t.Error("a negative entropy coefficient does not turn the bonus off")
	}
	for name, bad := range map[string]Config{
		"steps":  {},
		"actors": {TotalSteps: 1, Actors: -1},
		"gamma":  {TotalSteps: 1, Gamma: 2},
		"rate":   {TotalSteps: 1, LearningRate: -1},
		"rho":    {TotalSteps: 1, RhoBar: -1},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// On-policy (all ratios 1) V-trace is the n-step return bootstrapped at the
// end of the fragment, cut at a terminal step and bootstrapped at a truncated
// one.
func TestVTraceOnPolicy(t *testing.T) {
	steps := []step{{reward: 1}, {reward: 2}, {reward: 3, terminated: true}, {reward: 4}, {reward: 5, truncated: true}, {reward: 6}}
	values := []float64{0.5, 0.4, 0.3, 0.2, 0.1, 0.7}
	next := []float64{0.4, 0.3, 9, 0.1, 0.8, 1.5}
	ones := []float64{1, 1, 1, 1, 1, 1}
	const g = 0.9
	vs, adv := vtrace(steps, values, next, ones, g, 1, 1)
	want := []float64{
		1 + g*2 + g*g*3, 2 + g*3, 3, // terminal: no bootstrap
		4 + g*(5+g*0.8), 5 + g*0.8, // truncated: bootstrap with V(next)
		6 + g*1.5, // the fragment's end
	}
	for i := range want {
		if math.Abs(vs[i]-want[i]) > 1e-12 {
			t.Errorf("vs[%d] = %v, want %v", i, vs[i], want[i])
		}
	}
	// The advantage is r + γ·vs_{t+1} − V within an episode.
	if a := 1 + g*vs[1] - values[0]; math.Abs(adv[0]-a) > 1e-12 {
		t.Errorf("advantage %v, want %v", adv[0], a)
	}
	if math.Abs(adv[2]-(3-0.3)) > 1e-12 || math.Abs(adv[5]-(6+g*1.5-0.7)) > 1e-12 {
		t.Errorf("advantages %v", adv)
	}
}

// The ratios are clipped: a large ratio counts as RhoBar, a small one damps
// the step.
func TestVTraceClipsTheRatios(t *testing.T) {
	steps := []step{{reward: 1, terminated: true}}
	vs, _ := vtrace(steps, []float64{0}, []float64{0}, []float64{5}, 0.9, 1, 1)
	if vs[0] != 1 {
		t.Errorf("clipped at 1: %v", vs[0])
	}
	vs, _ = vtrace(steps, []float64{0}, []float64{0}, []float64{0.25}, 0.9, 1, 1)
	if vs[0] != 0.25 {
		t.Errorf("a small ratio: %v", vs[0])
	}
}

func cartPole() (env.Env, error) { return envs.NewCartPole(nil) }

func TestTrainRunsAndMeasures(t *testing.T) {
	res, err := Train(context.Background(), cartPole, Config{TotalSteps: 3000, Actors: 2, Unroll: 16, Batch: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != 3000 || res.Updates == 0 || res.Actor == nil || res.Critic == nil || len(res.Returns) == 0 {
		t.Fatalf("%d steps, %d updates, %d episodes", res.Steps, res.Updates, len(res.Returns))
	}
	if res.MeanLag < 0 || res.MaxLag < int(res.MeanLag) || !(res.StepsPerSecond > 0) {
		t.Fatalf("lag %v max %d, %v steps/s", res.MeanLag, res.MaxLag, res.StepsPerSecond)
	}
	if a := res.Policy()([]float64{0, 0, 0, 0}); len(a) != 1 {
		t.Fatalf("greedy action %v", a)
	}
	if a := res.Policy()([]float64{0}); a != nil {
		t.Fatalf("an observation of the wrong size gave %v", a)
	}
	// A budget that is not a multiple of the fragment length leaves a last,
	// smaller batch.
	res, err = Train(context.Background(), cartPole, Config{TotalSteps: 50, Actors: 1, Unroll: 16, Batch: 3, Seed: 1})
	if err != nil || res.Steps != 50 || res.Updates != 2 {
		t.Fatalf("%+v, %v", res, err)
	}
}

func TestTrainErrors(t *testing.T) {
	ctx := context.Background()
	if _, err := Train(ctx, nil, Config{TotalSteps: 10}); err == nil {
		t.Error("a nil constructor was accepted")
	}
	if _, err := Train(ctx, cartPole, Config{}); err == nil {
		t.Error("a zero budget was accepted")
	}
	boom := errors.New("boom")
	if _, err := Train(ctx, func() (env.Env, error) { return nil, boom }, Config{TotalSteps: 10}); !errors.Is(err, boom) {
		t.Errorf("a constructor error: %v", err)
	}
	if _, err := Train(ctx, func() (env.Env, error) { return &multi{}, nil }, Config{TotalSteps: 10}); err == nil {
		t.Error("a multi-discrete action space was accepted")
	}
	if _, err := Train(ctx, cartPole, Config{TotalSteps: 10, Hidden: []int{0}}); err == nil {
		t.Error("a hidden layer of 0 was accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := Train(cancelled, cartPole, Config{TotalSteps: 100_000, Seed: 1}); !errors.Is(err, context.Canceled) {
		t.Errorf("a cancelled context: %v", err)
	}
	// An environment that fails in an actor stops the run with its error.
	if _, err := Train(ctx, func() (env.Env, error) { return &failing{}, nil }, Config{TotalSteps: 100, Actors: 2}); !errors.Is(err, errStep) {
		t.Errorf("a failing environment: %v", err)
	}
	if _, err := Train(ctx, func() (env.Env, error) { return &failing{reset: true}, nil }, Config{TotalSteps: 100, Actors: 1}); !errors.Is(err, errStep) {
		t.Errorf("a failing reset: %v", err)
	}
}

var errStep = errors.New("step failed")

// failing is cart-pole whose step, or whose reset, fails.
type failing struct {
	cart  *envs.CartPole
	reset bool
}

func (f *failing) inner() *envs.CartPole {
	if f.cart == nil {
		f.cart, _ = envs.NewCartPole(nil)
	}
	return f.cart
}

func (f *failing) ObservationSpace() space.Space { return f.inner().ObservationSpace() }
func (f *failing) ActionSpace() space.Space      { return f.inner().ActionSpace() }

func (f *failing) Reset(rng *rand.Rand) ([]float64, error) {
	if f.reset {
		return nil, errStep
	}
	return f.inner().Reset(rng)
}

func (f *failing) Step([]float64) (env.Step, error) { return env.Step{}, errStep }

// tiny is a one-step task: the observation is (1), two actions, and the
// episode ends at once with the reward 1. Its observations can be given the
// wrong size, after the step (next) or at the reset (reset).
type tiny struct{ next, reset int }

func (tiny) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{0}, []float64{1})
	return b
}
func (tiny) ActionSpace() space.Space { d, _ := space.NewDiscrete(2); return d }
func (e tiny) Reset(*rand.Rand) ([]float64, error) {
	return make([]float64, max(1, e.reset)), nil
}
func (e tiny) Step([]float64) (env.Step, error) {
	return env.Step{Observation: make([]float64, max(1, e.next)), Reward: 1, Terminated: true}, nil
}

func TestLearnerErrors(t *testing.T) {
	ctx := context.Background()
	// A final observation of the wrong size fails the update, in a full batch
	// and in the last, partial one.
	for _, c := range []Config{{TotalSteps: 400, Actors: 2, Unroll: 4, Batch: 2}, {TotalSteps: 4, Actors: 1, Unroll: 4, Batch: 2}} {
		if _, err := Train(ctx, func() (env.Env, error) { return tiny{next: 3}, nil }, c); err == nil {
			t.Errorf("%+v: a next observation of the wrong size was accepted", c)
		}
	}
	// An observation of the wrong size at the reset fails the actor.
	if _, err := Train(ctx, func() (env.Env, error) { return tiny{reset: 3}, nil }, Config{TotalSteps: 10, Actors: 1}); err == nil {
		t.Error("a reset observation of the wrong size was accepted")
	}
	// The one-step task trains.
	if _, err := Train(ctx, func() (env.Env, error) { return tiny{}, nil }, Config{TotalSteps: 64, Actors: 1, Unroll: 8, Batch: 2}); err != nil {
		t.Fatal(err)
	}
}

func TestSampleAndArgmax(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	counts := [3]int{}
	for range 3000 {
		counts[sample(rng, []float64{0.2, 0.3, 0.5})]++
	}
	if counts[0] < 450 || counts[2] < 1350 {
		t.Fatalf("counts %v", counts)
	}
	// Rounding that leaves the sum below 1 falls on the last action.
	if a := sample(rand.New(rand.NewPCG(3, 4)), []float64{0, 0}); a != 1 {
		t.Fatalf("sample of zero probabilities: %d", a)
	}
	if argmax([]float64{1, 3, 2}) != 1 || argmax([]float64{2, 2}) != 0 {
		t.Fatal("argmax")
	}
}

// Progress reports every update, in order, with the steps the learner has
// received and the episodes of the update's fragments.
func TestProgressReportsEveryUpdate(t *testing.T) {
	var got []Iteration
	res, err := Train(context.Background(), cartPole, Config{TotalSteps: 3000, Actors: 2, Unroll: 16, Batch: 2, Seed: 1,
		Progress: func(it Iteration) { got = append(got, it) }})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != res.Updates {
		t.Fatalf("%d updates reported, %d made", len(got), res.Updates)
	}
	episodes, last := 0, 0
	for i, it := range got {
		if it.Index != i+1 || it.Steps <= last || it.MaxLag > res.MaxLag {
			t.Fatalf("update %d reported as %+v after %d steps", i, it, last)
		}
		if (it.Episodes == 0) != math.IsNaN(it.MeanReturn) {
			t.Fatalf("update %d: %d episodes with mean return %v", i, it.Episodes, it.MeanReturn)
		}
		episodes += it.Episodes
		last = it.Steps
	}
	if episodes != len(res.Returns) || last != res.Steps {
		t.Fatalf("reports count %d episodes and %d steps, the run %d and %d", episodes, last, len(res.Returns), res.Steps)
	}
}

// multi is cart-pole with a multi-discrete action space, which async refuses.
type multi struct{ failing }

func (multi) ActionSpace() space.Space { m, _ := space.NewMultiDiscrete(2, 2); return m }
