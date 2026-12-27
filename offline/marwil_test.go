package offline

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

func TestEpisodeReturns(t *testing.T) {
	data := []transition.Transition{
		{State: []float64{0}, Reward: 1, NextState: []float64{1}},
		{State: []float64{1}, Reward: 2, NextState: []float64{2}, Done: true},
		{State: []float64{5}, Reward: 3, NextState: []float64{6}}, // truncated: the next does not continue
		{State: []float64{0}, Reward: 4, NextState: []float64{1}},
	}
	got := episodeReturns(data, 0.5)
	want := []float64{1 + 0.5*2, 2, 3, 4}
	for i := range want {
		if math.Abs(got[i]-want[i]) > 1e-12 {
			t.Fatalf("returns %v, want %v", got, want)
		}
	}
}

func TestMARWILConfigChecks(t *testing.T) {
	c, err := MARWILConfig{}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	if c.TotalSteps != 5000 || c.Beta != 1 || c.Gamma != 0.99 || c.MaxWeight != 20 || c.NormRate != 0.01 || len(c.Hidden) != 2 {
		t.Errorf("defaults %+v", c)
	}
	for name, bad := range map[string]MARWILConfig{
		"steps":      {TotalSteps: -1},
		"gamma":      {Gamma: 1.5},
		"beta":       {Beta: -1},
		"beta inf":   {Beta: math.Inf(1)},
		"rate":       {NormRate: 2},
		"max weight": {MaxWeight: 0.5},
		"max inf":    {MaxWeight: math.Inf(1)},
	} {
		if _, err := bad.withDefaults(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestMARWILChecksItsInput(t *testing.T) {
	ctx := context.Background()
	disc, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	if _, err := MARWIL(ctx, nil, disc, MARWILConfig{}); err == nil {
		t.Error("an empty log was accepted")
	}
	if _, err := MARWIL(ctx, nil, box, MARWILConfig{}); err == nil {
		t.Error("an empty log was accepted for a box")
	}
	if _, err := MARWIL(ctx, smallLog(1, 1), space.MultiBinary{}, MARWILConfig{}); err == nil {
		t.Error("a multi-binary action space was accepted")
	}
	if _, err := MARWIL(ctx, smallLog(1, 1), disc, MARWILConfig{Beta: -1}); err == nil {
		t.Error("a bad configuration was accepted")
	}
	if _, err := MARWIL(ctx, smallLog(1, 1), disc, MARWILConfig{Hidden: []int{0}}); err == nil {
		t.Error("a hidden layer of zero neurons was accepted")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := MARWIL(cancelled, smallLog(1, 1), disc, MARWILConfig{TotalSteps: 5}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled context: %v", err)
	}
}

// On a log where action 1 always earns 1 and action 0 earns 0 in the same
// states, the weighting prefers action 1 although the log plays both equally.
func TestMARWILPrefersTheBetterAction(t *testing.T) {
	var data []transition.Transition
	for i := range 200 {
		x := []float64{float64(i%10) / 10}
		a := float64(i % 2)
		data = append(data, transition.Transition{State: x, Action: []float64{a}, Reward: a, NextState: x, Done: true, Probability: 0.5})
	}
	disc, _ := space.NewDiscrete(2)
	m, err := MARWIL(context.Background(), data, disc, MARWILConfig{TotalSteps: 400, Hidden: []int{8}, Beta: 2, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	bc, err := BehaviourCloning(context.Background(), data, disc, BCConfig{TotalSteps: 400, Hidden: []int{8}, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.5}
	pm, _ := m.Probs(x)
	pb, _ := bc.Probs(x)
	if !(pm[1] > 0.8) || math.Abs(pb[1]-0.5) > 0.15 {
		t.Fatalf("probability of the better action: MARWIL %.2f (want above 0.8), cloning %.2f (want near 0.5)", pm[1], pb[1])
	}
}

// For a box the weighting moves the action towards the rewarded one.
func TestMARWILOnABoxFollowsTheReward(t *testing.T) {
	var data []transition.Transition
	for i := range 200 {
		a := -1 + 2*float64(i%21)/20
		data = append(data, transition.Transition{State: []float64{0}, Action: []float64{a}, Reward: a, NextState: []float64{0}, Done: true, Probability: 1})
	}
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	m, err := MARWIL(context.Background(), data, box, MARWILConfig{TotalSteps: 600, Hidden: []int{8}, Beta: 2, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.Act([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	if !(a[0] > 0.2) {
		t.Fatalf("action %.2f, want towards the rewarded +1 (cloning gives the mean 0)", a[0])
	}
}
