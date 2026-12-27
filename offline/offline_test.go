package offline

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// randomCartPoleLog plays uniformly random actions and returns every transition.
// Random play is the behaviour: its log says nothing about good actions directly.
func randomCartPoleLog(t *testing.T, episodes int, seed uint64) []transition.Transition {
	t.Helper()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []transition.Transition
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		for {
			a := rng.IntN(2)
			st, err := e.Step([]float64{float64(a)})
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, transition.Transition{
				State: obs, Action: []float64{float64(a)}, Reward: st.Reward,
				NextState: st.Observation, Done: st.Terminated, Probability: 0.5,
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return out
}

func TestDiscreteLogsAreChecked(t *testing.T) {
	ok := []transition.Transition{{State: []float64{0}, Action: []float64{1}, NextState: []float64{0}, Probability: 1}}
	if _, err := checkDiscrete(ok, 2); err != nil {
		t.Fatalf("valid log rejected: %v", err)
	}
	bad := map[string][]transition.Transition{
		"empty":        nil,
		"fraction":     {{State: []float64{0}, Action: []float64{0.5}, NextState: []float64{0}}},
		"out of range": {{State: []float64{0}, Action: []float64{2}, NextState: []float64{0}}},
		"two actions":  {{State: []float64{0}, Action: []float64{0, 1}, NextState: []float64{0}}},
		"state size":   {{State: []float64{0}, Action: []float64{0}, NextState: []float64{0}}, {State: []float64{0, 1}, Action: []float64{0}, NextState: []float64{0}}},
	}
	for name, data := range bad {
		if _, err := checkDiscrete(data, 2); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestBehaviourCloningCopiesADeterministicLog(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	var data []transition.Transition
	for range 2000 {
		s := []float64{rng.Float64()*2 - 1, rng.Float64()*2 - 1}
		a := 0.0
		if s[0] > s[1] {
			a = 1
		}
		data = append(data, transition.Transition{State: s, Action: []float64{a}, NextState: s, Probability: 1})
	}
	sp, _ := space.NewDiscrete(2)
	bc, err := BehaviourCloning(context.Background(), data, sp, BCConfig{TotalSteps: 3000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	for _, tr := range data {
		a, err := bc.Act(tr.State)
		if err != nil {
			t.Fatal(err)
		}
		if a[0] == tr.Action[0] {
			right++
		}
	}
	if acc := float64(right) / float64(len(data)); acc < 0.97 {
		t.Fatalf("behaviour cloning agrees with the log on %.3f of the transitions, want at least 0.97", acc)
	}
}

func TestBehaviourCloningOnBoxFitsTheMean(t *testing.T) {
	var data []transition.Transition
	for i := range 500 {
		x := float64(i)/250 - 1
		data = append(data, transition.Transition{State: []float64{x}, Action: []float64{0.5 * x}, NextState: []float64{x}, Probability: 1})
	}
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	bc, err := BehaviourCloning(context.Background(), data, box, BCConfig{TotalSteps: 3000, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range []float64{-0.8, 0, 0.6} {
		a, err := bc.Act([]float64{x})
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(a[0]-0.5*x) > 0.05 {
			t.Fatalf("at %v the clone plays %v, want %v", x, a[0], 0.5*x)
		}
	}
}

func TestUnknownAlgorithmIsRejected(t *testing.T) {
	if _, err := TrainDiscrete(context.Background(), nil, 2, DiscreteConfig{Algorithm: "dreamer"}); err == nil {
		t.Fatal("unknown algorithm accepted")
	}
}

// The gate of v0.12: from a log of random play alone, the offline value learners
// find a good policy for cart-pole and behaviour cloning copies random play (about
// 22 per episode). The log has about 4,500 transitions.
func TestOfflineLearnersBeatBehaviourCloningOnRandomPlay(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several networks")
	}
	data := randomCartPoleLog(t, 200, 1)
	e, _ := envs.NewCartPole(nil)
	ctx := context.Background()
	sp, _ := space.NewDiscrete(2)
	bc, err := BehaviourCloning(ctx, data, sp, BCConfig{TotalSteps: 4000, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	score := func(pol func([]float64) []float64) float64 {
		sum, err := eval.Run(ctx, e, pol, eval.Config{Episodes: 50, Seed: 1001})
		if err != nil {
			t.Fatal(err)
		}
		return sum.MeanReturn
	}
	bcScore := score(func(o []float64) []float64 { a, _ := bc.Act(o); return a })
	t.Logf("behaviour cloning: %.1f", bcScore)
	if bcScore > 60 {
		t.Fatalf("behaviour cloning reaches %.1f on random play, want the random level (about 22)", bcScore)
	}
	for _, alg := range []string{CQL, IQL} {
		res, err := TrainDiscrete(ctx, data, 2, DiscreteConfig{Algorithm: alg, TotalSteps: 20000, Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		got := score(res.Policy())
		t.Logf("%s: %.1f", alg, got)
		if got < 150 {
			t.Fatalf("%s reaches %.1f from random play, want at least 150", alg, got)
		}
	}
}
