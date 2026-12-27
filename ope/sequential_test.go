package ope

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

// chainModel is a tabular chain for the sequential estimators: states 0 to 3
// are running, state 4 is the goal. Action 0 moves left, 1 moves right, and the
// action is flipped with probability slip. Reaching the goal pays 1 and ends the
// episode. Observations are one-hot vectors of length five.
type chainModel struct {
	slip  float64
	gamma float64
	v     [5]float64    // value of the target policy by value iteration
	q     [4][2]float64 // action values of the target policy
}

const (
	chainGoal = 4
	chainFlip = 0.1
	chainDisc = 0.9
)

// targetProbs is the target policy: it moves right with probability 0.9.
func targetProbs(x []float64) []float64 {
	if argmaxOf(x) == chainGoal {
		return []float64{0.5, 0.5}
	}
	return []float64{0.1, 0.9}
}

// behaviourProbs is the logging policy: it chooses uniformly.
func behaviourProbs(_ []float64) []float64 { return []float64{0.5, 0.5} }

func argmaxOf(x []float64) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

func oneHot(s int) []float64 {
	x := make([]float64, 5)
	x[s] = 1
	return x
}

// chainNext returns the next state, the reward and whether the episode ends
// after the action a is carried out without a flip.
func chainNext(s, a int) (int, float64, bool) {
	next := s - 1
	if a == 1 {
		next = s + 1
	}
	next = max(next, 0)
	if next == chainGoal {
		return next, 1, true
	}
	return next, 0, false
}

// newChainModel computes the exact values of the target policy by iterating the
// Bellman equation over the chain.
func newChainModel() chainModel {
	m := chainModel{slip: chainFlip, gamma: chainDisc}
	for iter := 0; iter < 2000; iter++ {
		for s := 0; s < chainGoal; s++ {
			for a := 0; a < 2; a++ {
				q := 0.0
				for _, eff := range []struct {
					act int
					p   float64
				}{{a, 1 - chainFlip}, {1 - a, chainFlip}} {
					next, r, done := chainNext(s, eff.act)
					down := 0.0
					if !done {
						down = m.v[next]
					}
					q += eff.p * (r + chainDisc*down)
				}
				m.q[s][a] = q
			}
			pi := targetProbs(oneHot(s))
			m.v[s] = pi[0]*m.q[s][0] + pi[1]*m.q[s][1]
		}
	}
	return m
}

// trueValue is the value of the target policy in the start state 0.
func (m chainModel) trueValue() float64 { return m.v[0] }

// qFunc returns the exact Q-function of the target policy.
func (m chainModel) qFunc() QFunc {
	return func(state []float64) ([]float64, error) {
		if len(state) != 5 {
			return nil, errTestSize
		}
		s := argmaxOf(state)
		if s == chainGoal {
			return []float64{0, 0}, nil
		}
		return []float64{m.q[s][0], m.q[s][1]}, nil
	}
}

var errTestSize = errors.New("state has the wrong size")

// simulate runs episodes of the logging policy and returns the log.
func simulate(rng *rand.Rand, episodes int, slip float64) []transition.Transition {
	var log []transition.Transition
	for e := 0; e < episodes; e++ {
		s := 0
		for {
			a := rng.IntN(2)
			effective := a
			if rng.Float64() < slip {
				effective = 1 - a
			}
			next := s - 1
			if effective == 1 {
				next = s + 1
			}
			next = max(next, 0)
			r := 0.0
			done := next == chainGoal
			if done {
				r = 1
			}
			log = append(log, transition.Transition{
				State:       oneHot(s),
				Action:      []float64{float64(a)},
				Reward:      r,
				NextState:   oneHot(next),
				Done:        done,
				Probability: 0.5,
			})
			if done {
				break
			}
			s = next
		}
	}
	return log
}

func TestEpisodesSplitAtDone(t *testing.T) {
	data := []transition.Transition{
		{Done: false}, {Done: true}, {Done: false}, {Done: true}, {Done: false}, {Done: false},
	}
	eps, unfinished := Episodes(data)
	if len(eps) != 2 || len(eps[0]) != 2 || len(eps[1]) != 2 {
		t.Fatalf("episodes %v, want two of two steps", lengths(eps))
	}
	if unfinished != 2 {
		t.Fatalf("unfinished %d, want 2", unfinished)
	}
	if eps, unfinished := Episodes(nil); len(eps) != 0 || unfinished != 0 {
		t.Fatal("empty log has episodes")
	}
}

func lengths(eps [][]transition.Transition) []int {
	out := make([]int, len(eps))
	for i, e := range eps {
		out[i] = len(e)
	}
	return out
}

func TestSeqOptionsAreValidated(t *testing.T) {
	cases := map[string]SeqOptions{
		"gamma above 1":    {Gamma: 1.5},
		"negative gamma":   {Gamma: -0.1},
		"negative clip":    {MaxWeight: -1},
		"NaN clip":         {MaxWeight: math.NaN()},
		"negative samples": {Bootstrap: -2},
	}
	data := simulate(rand.New(rand.NewPCG(1, 1)), 2, 0)
	for name, opt := range cases {
		if _, err := PDIS(data, targetProbs, opt); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

func TestSeqPrepareRejectsBadInput(t *testing.T) {
	good := simulate(rand.New(rand.NewPCG(2, 2)), 3, 0)
	bad := func(mutate func(d []transition.Transition) []transition.Transition) []transition.Transition {
		return mutate(append([]transition.Transition(nil), good...))
	}
	wrongProbs := func(x []float64) []float64 { return []float64{0.2, 0.2, 0.6} }
	notDistribution := func(x []float64) []float64 { return []float64{0.2, 0.2} }
	empty := func(x []float64) []float64 { return nil }
	cases := []struct {
		name   string
		data   []transition.Transition
		target Probabilities
		want   string
	}{
		{"no data", nil, targetProbs, "no finished episode"},
		{"no complete episode", bad(func(d []transition.Transition) []transition.Transition {
			return d[:1]
		}), targetProbs, "no finished episode"},
		{"no target", good, nil, "no target policy"},
		{"target returns nothing", good, empty, "no probabilities"},
		{"target changes its size", good, func(x []float64) []float64 {
			if argmaxOf(x) == 0 {
				return []float64{0.5, 0.5}
			}
			return wrongProbs(x)
		}, "must cover the same actions"},
		{"target not a distribution", good, notDistribution, "sum to"},
		{"nan reward", bad(func(d []transition.Transition) []transition.Transition {
			d[0].Reward = math.NaN()
			return d
		}), targetProbs, "not finite"},
		{"action out of range", bad(func(d []transition.Transition) []transition.Transition {
			d[0].Action = []float64{5}
			return d
		}), targetProbs, "not an index"},
		{"zero probability", bad(func(d []transition.Transition) []transition.Transition {
			d[0].Probability = 0
			return d
		}), targetProbs, "must be in (0, 1]"},
	}
	for _, c := range cases {
		_, err := PDIS(c.data, c.target, SeqOptions{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v, want one containing %q", c.name, err, c.want)
		}
	}
}

func TestPDISOfOneStepEpisodesIsIPS(t *testing.T) {
	// every episode has one step, so the per-decision estimate is the one-step IPS
	rng := rand.New(rand.NewPCG(3, 3))
	var data []transition.Transition
	for i := 0; i < 200; i++ {
		a := rng.IntN(2)
		x := []float64{rng.Float64(), 1}
		data = append(data, transition.Transition{
			State: x, Action: []float64{float64(a)}, Reward: float64(a) + x[0],
			NextState: x, Done: true, Probability: 0.5,
		})
	}
	target := func(x []float64) []float64 { return []float64{0.3, 0.7} }
	seq, err := PDIS(data, target, SeqOptions{Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	one, err := IPS(data, target, Options{Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(seq.Value-one.Value) > 1e-12 {
		t.Fatalf("PDIS %v, IPS %v: one-step episodes must agree", seq.Value, one.Value)
	}
}

func TestSelfNormalizedOfOneStepEpisodesIsSNIPS(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(4, 4)), 300, 0)
	// one-step episodes: keep only the first transition of each episode
	var single []transition.Transition
	for _, ep := range episodesOf(data) {
		first := ep[0]
		first.Done = true
		single = append(single, first)
	}
	sn, err := SelfNormalized(single, targetProbs, SeqOptions{Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	snips, err := SNIPS(single, targetProbs, Options{Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(sn.Value-snips.Value) > 1e-12 {
		t.Fatalf("self-normalized IS %v, SNIPS %v: must agree on one-step episodes", sn.Value, snips.Value)
	}
}

func episodesOf(data []transition.Transition) [][]transition.Transition {
	eps, _ := Episodes(data)
	return eps
}

func TestPDISWithTheBehaviourPolicyIsTheMeanDiscountedReturn(t *testing.T) {
	// with the target equal to the logging policy every ratio is one, so the
	// estimate is the mean of the discounted returns of the episodes
	data := simulate(rand.New(rand.NewPCG(5, 5)), 100, 0)
	opt := SeqOptions{Gamma: 0.9, Bootstrap: 10}
	got, err := PDIS(data, behaviourProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	want := 0.0
	eps := episodesOf(data)
	for _, ep := range eps {
		disc := 1.0
		for _, st := range ep {
			want += disc * st.Reward / float64(len(eps))
			disc *= 0.9
		}
	}
	if math.Abs(got.Value-want) > 1e-12 {
		t.Fatalf("PDIS %v, mean discounted return %v", got.Value, want)
	}
	sn, err := SelfNormalized(data, behaviourProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(sn.Value-want) > 1e-12 {
		t.Fatalf("self-normalized %v, want %v: with unit ratios the normalization is the mean", sn.Value, want)
	}
}

func TestSequentialDRWithTheBehaviourPolicyIsTheMeanDiscountedReturn(t *testing.T) {
	// unit ratios and a zero model: the recursion is the discounted return
	data := simulate(rand.New(rand.NewPCG(6, 6)), 100, 0)
	zero := func(state []float64) ([]float64, error) { return []float64{0, 0}, nil }
	opt := SeqOptions{Gamma: 0.9, Bootstrap: 10}
	dr, err := SequentialDR(data, behaviourProbs, zero, opt)
	if err != nil {
		t.Fatal(err)
	}
	pdis, err := PDIS(data, behaviourProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(dr.Value-pdis.Value) > 1e-12 {
		t.Fatalf("sequential DR %v, PDIS %v", dr.Value, pdis.Value)
	}
}

func TestDirectMethodWithTheExactModelIsTheStartValue(t *testing.T) {
	m := newChainModel()
	data := simulate(rand.New(rand.NewPCG(7, 7)), 50, chainFlip)
	got, err := DirectMethod(data, targetProbs, m.qFunc(), SeqOptions{Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(got.Value-m.trueValue()) > 1e-9 {
		t.Fatalf("direct method %v, exact value %v", got.Value, m.trueValue())
	}
}

func TestSequentialEstimatorsNeedAModelWhenTheyUseOne(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(8, 8)), 2, 0)
	if _, err := SequentialDR(data, targetProbs, nil, SeqOptions{}); err == nil || !strings.Contains(err.Error(), "FQE") {
		t.Errorf("SequentialDR without a model: %v", err)
	}
	if _, err := DirectMethod(data, targetProbs, nil, SeqOptions{}); err == nil {
		t.Error("DirectMethod without a model accepted")
	}
}

func TestQFunctionErrorsAreReturned(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(9, 9)), 2, 0)
	if _, err := SequentialDR(data, targetProbs, func(s []float64) ([]float64, error) {
		return nil, errTestSize
	}, SeqOptions{}); err == nil {
		t.Error("error of the model not returned by SequentialDR")
	}
	if _, err := DirectMethod(data, targetProbs, func(s []float64) ([]float64, error) {
		return nil, errTestSize
	}, SeqOptions{}); err == nil {
		t.Error("error of the model not returned by DirectMethod")
	}
	short := func(s []float64) ([]float64, error) { return []float64{1}, nil }
	if _, err := SequentialDR(data, targetProbs, short, SeqOptions{}); err == nil || !strings.Contains(err.Error(), "same actions") {
		t.Errorf("wrong-sized model accepted by SequentialDR: %v", err)
	}
	if _, err := DirectMethod(data, targetProbs, short, SeqOptions{}); err == nil {
		t.Error("wrong-sized model accepted by DirectMethod")
	}
}

func TestFQEConfigIsValidated(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(10, 10)), 2, 0)
	cases := map[string]FQEConfig{
		"gamma":      {Gamma: 2},
		"iterations": {Iterations: -1},
		"epochs":     {Epochs: -1},
		"batch":      {BatchSize: -1},
		"rate":       {LearningRate: math.Inf(1)},
	}
	for name, cfg := range cases {
		if _, err := FQE(context.Background(), data, targetProbs, cfg); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := FQE(context.Background(), nil, targetProbs, FQEConfig{}); err == nil {
		t.Error("FQE without data accepted")
	}
	if _, err := FQE(context.Background(), data, nil, FQEConfig{}); err == nil {
		t.Error("FQE without a target accepted")
	}
	if _, err := FQE(context.Background(), data, func(x []float64) []float64 { return nil }, FQEConfig{}); err == nil {
		t.Error("FQE with an empty target accepted")
	}
	mixed := append([]transition.Transition(nil), data...)
	mixed[1].State = []float64{1}
	if _, err := FQE(context.Background(), mixed, targetProbs, FQEConfig{}); err == nil || !strings.Contains(err.Error(), "same size") {
		t.Errorf("FQE with mixed state sizes: %v", err)
	}
	mixed = append([]transition.Transition(nil), data...)
	mixed[0].Action = []float64{9}
	if _, err := FQE(context.Background(), mixed, targetProbs, FQEConfig{}); err == nil {
		t.Error("FQE with an action out of range accepted")
	}
	nan := append([]transition.Transition(nil), data...)
	nan[0].Reward = math.NaN()
	if _, err := FQE(context.Background(), nan, targetProbs, FQEConfig{}); err == nil {
		t.Error("FQE with a NaN reward accepted")
	}
}

func TestFQEFitsTheExactValueOfTheChain(t *testing.T) {
	m := newChainModel()
	data := simulate(rand.New(rand.NewPCG(11, 11)), 300, chainFlip)
	q, err := FQE(context.Background(), data, targetProbs, FQEConfig{Gamma: chainDisc, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	got, err := DirectMethod(data, targetProbs, q, SeqOptions{Gamma: chainDisc, Bootstrap: 10})
	if err != nil {
		t.Fatal(err)
	}
	if rel := math.Abs(got.Value-m.trueValue()) / m.trueValue(); rel > 0.1 {
		t.Fatalf("FQE value %v, exact %v: relative error %.3f", got.Value, m.trueValue(), rel)
	}
	again, _ := FQE(context.Background(), data, targetProbs, FQEConfig{Gamma: chainDisc, Seed: 1})
	a, _ := q([]float64{1, 0, 0, 0, 0})
	b, _ := again([]float64{1, 0, 0, 0, 0})
	if a[0] != b[0] || a[1] != b[1] {
		t.Fatal("FQE with the same seed differs")
	}
}

func TestFQEPredictionErrorIsReturned(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(12, 12)), 20, 0)
	q, err := FQE(context.Background(), data, targetProbs, FQEConfig{Iterations: 1, Epochs: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := q([]float64{1}); err == nil {
		t.Fatal("a state of the wrong size was accepted")
	}
}

func TestMaxWeightClipsThePerStepRatios(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(13, 13)), 50, 0)
	opt := SeqOptions{Gamma: 0.9, Bootstrap: 10}
	unclipped, err := PDIS(data, targetProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	// the largest ratio of this target and log is 0.9 / 0.5 = 1.8: a bound at
	// or above it changes nothing
	opt.MaxWeight = 1.8
	atBound, err := PDIS(data, targetProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	if atBound.Value != unclipped.Value {
		t.Fatalf("a bound at the largest ratio changed the estimate: %v and %v", atBound.Value, unclipped.Value)
	}
	// a tighter bound caps the ratios and so changes the estimate
	opt.MaxWeight = 0.5
	clipped, err := PDIS(data, targetProbs, opt)
	if err != nil {
		t.Fatal(err)
	}
	if clipped.Value == unclipped.Value {
		t.Fatal("a bound below the largest ratio left the estimate unchanged")
	}
}

func TestFQEStopsOnCancel(t *testing.T) {
	data := simulate(rand.New(rand.NewPCG(7, 7)), 20, 0)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := FQE(ctx, data, targetProbs, FQEConfig{}); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v, want context.Canceled", err)
	}
}
