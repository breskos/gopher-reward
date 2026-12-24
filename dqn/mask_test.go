package dqn

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// forbiddenBandit counts the pulls of the forbidden arm.
type forbiddenBandit struct {
	*envs.Bandit
	forbidden int
	hits      int
}

func (f *forbiddenBandit) Step(action []float64) (env.Step, error) {
	if int(action[0]) == f.forbidden {
		f.hits++
	}
	return f.Bandit.Step(action)
}

func newForbiddenBandit(t *testing.T) *forbiddenBandit {
	t.Helper()
	b, err := envs.NewBandit([]float64{0.9, 0.5, 0.1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return &forbiddenBandit{Bandit: b}
}

func allowAllButZero(obs []float64) []bool { return []bool{false, true, true} }

// The masked network never plays the forbidden arm, neither while exploring nor
// when it is evaluated, and it prefers the best allowed arm. Without the mask the
// same run plays it, so the check would notice a mask that is ignored. The three
// variants share the masking code, so each is checked.
func TestMaskedDQNNeverPlaysTheForbiddenArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains several networks")
	}
	variants := map[string]Config{
		"standard":      {},
		"dueling":       {Dueling: true},
		"quantiles":     {Quantiles: 8},
		"noisy":         {Noisy: true},
		"double n-step": {Double: true, NSteps: 3},
	}
	for name, v := range variants {
		cfg := v
		cfg.TotalSteps = 4000
		cfg.Hidden = []int{16}
		cfg.Warmup = 200
		cfg.Seed = 1

		masked := newForbiddenBandit(t)
		cfg.ActionMask = allowAllButZero
		res, err := Train(context.Background(), masked, cfg)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if masked.hits != 0 {
			t.Errorf("%s: the masked network pulled the forbidden arm %d times", name, masked.hits)
		}
		obs, err := masked.Reset(rand.New(rand.NewPCG(1, 2)))
		if err != nil {
			t.Fatal(err)
		}
		if a := MaskedGreedy(res.Q, allowAllButZero)(obs)[0]; a != 1 {
			t.Errorf("%s: masked greedy picks arm %v, want the best allowed arm 1", name, a)
		}

		open := newForbiddenBandit(t)
		cfg.ActionMask = nil
		if _, err := Train(context.Background(), open, cfg); err != nil {
			t.Fatalf("%s unmasked: %v", name, err)
		}
		if open.hits == 0 {
			t.Errorf("%s: the unmasked network never pulled the best arm; the masked check proves nothing", name)
		}
	}
}

func TestDQNActionMaskIsValidated(t *testing.T) {
	cfg := Config{TotalSteps: 50, Hidden: []int{4}, Warmup: 1, Seed: 1}
	cfg.ActionMask = func([]float64) []bool { return []bool{true} }
	if _, err := Train(context.Background(), newForbiddenBandit(t), cfg); err == nil {
		t.Error("a mask with the wrong length was accepted")
	}
	cfg.ActionMask = func([]float64) []bool { return []bool{false, false, false} }
	if _, err := Train(context.Background(), newForbiddenBandit(t), cfg); err == nil {
		t.Error("a mask that allows no action was accepted")
	}
}

// penaltyBandit makes the forbidden arm cost −1 every time it is pulled.
type penaltyBandit struct{ forbiddenBandit }

func (p *penaltyBandit) Step(action []float64) (env.Step, error) {
	st, err := p.forbiddenBandit.Step(action)
	if err == nil && int(action[0]) == p.forbidden {
		st.Reward = -1
	}
	return st, err
}

// Without a mask the network learns from the penalties alone to avoid the arm; its
// greedy choice is the best allowed arm 1.
func TestPenaltyTeachesUnmaskedDQNToAvoidTheArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a network")
	}
	open := &penaltyBandit{forbiddenBandit{Bandit: newForbiddenBandit(t).Bandit, forbidden: 0}}
	res, err := Train(context.Background(), open, Config{TotalSteps: 4000, Hidden: []int{16}, Warmup: 200, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	obs, err := open.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if a := Greedy(res.Q)(obs)[0]; a != 1 {
		t.Fatalf("unmasked greedy picks arm %v after the penalties, want the best allowed arm 1", a)
	}
}

// The masked greedy policy answers the default action when the observation or the
// mask does not fit the network.
func TestDQNMaskedGreedyDefendsAgainstBadInput(t *testing.T) {
	net, err := nn.New(nn.Config{Inputs: 2, Hidden: []int{4}, Outputs: 3, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	short := func([]float64) []bool { return []bool{true} }
	if got := MaskedGreedy(net, short)([]float64{0, 0}); got[0] != 0 {
		t.Errorf("wrong mask size gave %v, want the default", got)
	}
	good := func([]float64) []bool { return []bool{true, true, true} }
	if got := MaskedGreedy(net, good)([]float64{0, 0, 0}); got[0] != 0 {
		t.Errorf("wrong observation size gave %v, want the default", got)
	}
}
