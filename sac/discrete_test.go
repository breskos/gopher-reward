package sac

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// The actor gradient q_k(f_k − J) matches finite differences of J over the logits,
// with and without a mask, and forbidden logits get no gradient.
func TestDiscretePolicyGradientMatchesFiniteDifferences(t *testing.T) {
	z := []float64{0.4, -0.2, 0.8, 0.1}
	qv := []float64{1.5, -0.3, 0.7, 0.2}
	const alpha = 0.3
	for _, m := range [][]bool{nil, {true, false, true, true}} {
		loss := func(logits []float64) (float64, []float64) {
			q := restrict(softmax(logits), m)
			dz := make([]float64, len(logits))
			return policyGradient(q, qv, m, alpha, dz), dz
		}
		_, dz := loss(z)
		const h = 1e-6
		for b := range z {
			zp := append([]float64(nil), z...)
			zm := append([]float64(nil), z...)
			zp[b] += h
			zm[b] -= h
			lp, _ := loss(zp)
			lm, _ := loss(zm)
			num := (lp - lm) / (2 * h)
			if math.Abs(num-dz[b]) > 1e-5 {
				t.Errorf("mask %v, logit %d: analytic %.8f, numeric %.8f", m, b, dz[b], num)
			}
			if m != nil && !m[b] && dz[b] != 0 {
				t.Errorf("forbidden logit %d has gradient %v", b, dz[b])
			}
		}
	}
}

// softmax returns the probabilities of the logits z.
func softmax(z []float64) []float64 {
	m := z[0]
	for _, v := range z {
		m = math.Max(m, v)
	}
	p := make([]float64, len(z))
	sum := 0.0
	for i, v := range z {
		p[i] = math.Exp(v - m)
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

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

func newBanditForTest(t *testing.T) *forbiddenBandit {
	t.Helper()
	b, err := envs.NewBandit([]float64{0.9, 0.5, 0.1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return &forbiddenBandit{Bandit: b}
}

func forbidZero(obs []float64) []bool { return []bool{false, true, true} }

// The masked policy never pulls the forbidden best arm, and its evaluation picks the
// best allowed one.
func TestDiscreteSACNeverPullsTheForbiddenArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	bandit := newBanditForTest(t)
	res, err := TrainDiscrete(context.Background(), bandit, DiscreteConfig{
		TotalSteps: 3000, Hidden: []int{16}, Warmup: 200, BatchSize: 64, BufferSize: 3000,
		Alpha: 0.05, ActionMask: forbidZero, Seed: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if bandit.hits != 0 {
		t.Fatalf("masked policy pulled the forbidden arm %d times", bandit.hits)
	}
	probs, err := res.Actor.Predict([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	if got := GreedyDiscrete(res.Actor, forbidZero)([]float64{0})[0]; got != 1 {
		t.Fatalf("masked greedy picks %v (probabilities %v), want the best allowed arm 1", got, probs)
	}
}

// Without a mask the same learner finds the best arm, so the masked test above
// is not the result of a learner that cannot learn at all. With the temperature
// learned, it moves away from its start of one and stays a positive number.
func TestDiscreteSACFindsTheBestArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	bandit := newBanditForTest(t)
	res, err := TrainDiscrete(context.Background(), bandit, DiscreteConfig{
		TotalSteps: 3000, Hidden: []int{16}, Warmup: 200, BatchSize: 64, BufferSize: 3000,
		Alpha: 0.05, Seed: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := GreedyDiscrete(res.Actor, nil)([]float64{0})[0]; got != 0 {
		t.Fatalf("greedy picks %v, want the best arm 0", got)
	}
	learned, err := TrainDiscrete(context.Background(), newBanditForTest(t), DiscreteConfig{
		TotalSteps: 1500, Hidden: []int{16}, Warmup: 200, BatchSize: 64, BufferSize: 3000, Seed: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if !(learned.Alpha > 0) || math.IsInf(learned.Alpha, 0) {
		t.Fatalf("learned temperature %v is not a positive number", learned.Alpha)
	}
	if learned.Alpha == 1 {
		t.Fatal("the learned temperature never moved from its start of one")
	}
}

func TestDiscreteSACRejectsBadInput(t *testing.T) {
	cont, _ := envs.NewPendulum(nil)
	if _, err := TrainDiscrete(context.Background(), cont, DiscreteConfig{TotalSteps: 10}); err == nil {
		t.Error("a Box action space was accepted")
	}
	if _, err := TrainDiscrete(context.Background(), newBanditForTest(t), DiscreteConfig{}); err == nil {
		t.Error("zero steps accepted")
	}
	if _, err := TrainDiscrete(context.Background(), newBanditForTest(t), DiscreteConfig{TotalSteps: 10, Tau: 2}); err == nil {
		t.Error("Tau above one accepted")
	}
	if _, err := TrainDiscrete(context.Background(), newBanditForTest(t), DiscreteConfig{TotalSteps: 10, Alpha: -1}); err == nil {
		t.Error("negative alpha accepted")
	}
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := TrainDiscrete(cancelled, newBanditForTest(t), DiscreteConfig{TotalSteps: 10, Warmup: 1}); err == nil {
		t.Error("a cancelled context was ignored")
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

// Without a mask the policy learns from the penalties alone to avoid the arm: its
// greedy choice is the best allowed arm 1.
func TestPenaltyTeachesUnmaskedDiscreteSACToAvoidTheArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	open := &penaltyBandit{forbiddenBandit{Bandit: newBanditForTest(t).Bandit, forbidden: 0}}
	res, err := TrainDiscrete(context.Background(), open, DiscreteConfig{
		TotalSteps: 3000, Hidden: []int{16}, Warmup: 200, BatchSize: 64, BufferSize: 3000, Alpha: 0.05, Seed: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := GreedyDiscrete(res.Actor, nil)([]float64{0})[0]; got != 1 {
		t.Fatalf("unmasked greedy picks %v after the penalties, want the best allowed arm 1", got)
	}
}

// On cart-pole the steps do not end, so the targets bootstrap from the next state,
// with and without a mask. The run must finish with finite values and a policy that
// sums to one on every state.
func TestDiscreteSACBootstrapsFromNonTerminalStates(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	for _, withMask := range []bool{false, true} {
		e, err := envs.NewCartPole(nil)
		if err != nil {
			t.Fatal(err)
		}
		cfg := DiscreteConfig{TotalSteps: 1500, Hidden: []int{16}, Warmup: 200, BatchSize: 32, BufferSize: 1500, Seed: 3}
		if withMask {
			// Action 1 (push right) is forbidden once the cart is far to the right.
			cfg.ActionMask = func(obs []float64) []bool { return []bool{true, obs[0] < 1.5} }
		}
		res, err := TrainDiscrete(context.Background(), e, cfg)
		if err != nil {
			t.Fatalf("mask %v: %v", withMask, err)
		}
		if res.Updates == 0 {
			t.Fatalf("mask %v: no update was made", withMask)
		}
		if math.IsNaN(res.Alpha) || math.IsInf(res.Alpha, 0) || res.Alpha <= 0 {
			t.Fatalf("mask %v: temperature %v", withMask, res.Alpha)
		}
		for _, o := range [][]float64{{0, 0, 0, 0}, {2, 0, 0.1, 0}} {
			p, err := res.Actor.Predict(o)
			if err != nil {
				t.Fatal(err)
			}
			sum := p[0] + p[1]
			if math.Abs(sum-1) > 1e-9 {
				t.Fatalf("mask %v: probabilities %v do not sum to one", withMask, p)
			}
		}
	}
}

// GreedyDiscrete answers the default action when the observation or the mask does
// not fit the actor.
func TestGreedyDiscreteDefendsAgainstBadInput(t *testing.T) {
	net, err := nn.New(nn.Config{Inputs: 2, Hidden: []int{4}, Outputs: 3, HiddenActivation: nn.ReLU, OutputActivation: nn.Softmax, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if got := GreedyDiscrete(net, nil)([]float64{0, 0, 0}); got[0] != 0 {
		t.Errorf("wrong observation size gave %v, want the default", got)
	}
	short := func([]float64) []bool { return []bool{true} }
	if got := GreedyDiscrete(net, short)([]float64{0, 0}); got[0] != 0 {
		t.Errorf("wrong mask size gave %v, want the default", got)
	}
}
