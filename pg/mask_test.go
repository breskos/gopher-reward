package pg

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/rollout"
	"github.com/breskos/gopher-reward/space"
)

// forbiddenBandit counts the times the forbidden arm is pulled.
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

func maskBandit(t *testing.T) *forbiddenBandit {
	t.Helper()
	b, err := envs.NewBandit([]float64{0.9, 0.5, 0.1}, nil)
	if err != nil {
		t.Fatal(err)
	}
	return &forbiddenBandit{Bandit: b, forbidden: 0}
}

func allowAllButZero(obs []float64) []bool { return []bool{false, true, true} }

// The masked policy never takes the forbidden arm, even though it is the best one,
// and the masked evaluation picks the best allowed arm. Without the mask the same
// run does take it, so the test would notice a mask that is ignored.
func TestMaskedPPONeverPullsTheForbiddenArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	cfg := Config{Method: PPO, TotalSteps: 6000, Rollout: 256, Hidden: []int{16}, Seed: 1}

	masked := maskBandit(t)
	cfg.ActionMask = allowAllButZero
	res, err := Train(context.Background(), masked, cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	if masked.hits != 0 {
		t.Fatalf("masked policy pulled the forbidden arm %d times", masked.hits)
	}
	obs, err := masked.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if a := MaskedGreedy(res.Actor, allowAllButZero)(obs)[0]; a != 1 {
		t.Fatalf("masked greedy picks arm %v, want the best allowed arm 1", a)
	}

	open := maskBandit(t)
	cfg.ActionMask = nil
	if _, err := Train(context.Background(), open, cfg, nil); err != nil {
		t.Fatal(err)
	}
	if open.hits == 0 {
		t.Fatal("the unmasked policy never pulled the best arm; the masked test proves nothing")
	}
}

func TestActionMaskIsValidated(t *testing.T) {
	cfg := Config{Method: PPO, TotalSteps: 10, Rollout: 8, Hidden: []int{4}, Seed: 1}
	cfg.ActionMask = func([]float64) []bool { return []bool{true} }
	if _, err := Train(context.Background(), maskBandit(t), cfg, nil); err == nil {
		t.Error("a mask with the wrong length was accepted")
	}
	cfg.ActionMask = func([]float64) []bool { return []bool{false, false, false} }
	if _, err := Train(context.Background(), maskBandit(t), cfg, nil); err == nil {
		t.Error("a mask that allows no action was accepted")
	}
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	cfg.ActionMask = allowAllButZero
	if _, err := Train(context.Background(), contBox{env: maskBandit(t), box: box}, cfg, nil); err == nil {
		t.Error("a mask on a Box action space was accepted")
	}
}

// contBox gives the bandit a Box action space, to check that a mask is refused there.
type contBox struct {
	env *forbiddenBandit
	box space.Box
}

func (c contBox) ObservationSpace() space.Space         { return c.env.ObservationSpace() }
func (c contBox) ActionSpace() space.Space              { return c.box }
func (c contBox) Reset(r *rand.Rand) ([]float64, error) { return c.env.Reset(r) }
func (c contBox) Step(a []float64) (env.Step, error)    { return c.env.Step(a) }

// The masked loss has the gradient of the renormalized policy with respect to the
// logits, checked against finite differences, for the policy loss and the entropy.
func TestMaskedDiscreteGradientMatchesFiniteDifferences(t *testing.T) {
	z := []float64{0.3, -0.4, 0.9, 0.1}
	m := []bool{true, false, true, true}
	const action, beta, adv, eps = 2, 0.1, 0.7, 0.2

	loss := func(logits []float64, old float64) (float64, []float64) {
		y := softmax(logits)
		h := &polHead{steps: []rollout.Step{{Action: action, LogProb: old}}, adv: []float64{adv},
			method: PPO, eps: eps, masks: [][]bool{m}}
		dz := make([]float64, len(logits))
		l := h.grad(0, y, dz, beta)
		return l, dz
	}

	old := logp(mask.Renormalize(softmax(z), m), action)
	base, dz := loss(z, old)
	const h = 1e-6
	for b := range z {
		zp := append([]float64(nil), z...)
		zm := append([]float64(nil), z...)
		zp[b] += h
		zm[b] -= h
		lp, _ := loss(zp, old)
		lm, _ := loss(zm, old)
		num := (lp - lm) / (2 * h)
		if math.Abs(num-dz[b]) > 1e-5 {
			t.Errorf("logit %d: analytic %.8f, numeric %.8f (loss %.6f)", b, dz[b], num, base)
		}
		if !m[b] && dz[b] != 0 {
			t.Errorf("forbidden logit %d has gradient %v", b, dz[b])
		}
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

// Without a mask the policy learns from the penalties alone to avoid the arm (its
// greedy choice is the best allowed arm 1); with a mask it never pulls the arm.
func TestPenaltyTeachesUnmaskedPPOToAvoidTheArm(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a policy")
	}
	cfg := Config{Method: PPO, TotalSteps: 6000, Rollout: 256, Hidden: []int{16}, Seed: 1}
	open := &penaltyBandit{forbiddenBandit{Bandit: maskBandit(t).Bandit, forbidden: 0}}
	res, err := Train(context.Background(), open, cfg, nil)
	if err != nil {
		t.Fatal(err)
	}
	obs, err := open.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if a := Greedy(res.Actor)(obs)[0]; a != 1 {
		t.Fatalf("unmasked greedy picks arm %v after the penalties, want the best allowed arm 1", a)
	}
}

// The masked greedy policy answers the default action when the observation or the
// mask does not fit the network.
func TestMaskedGreedyDefendsAgainstBadInput(t *testing.T) {
	net, err := newActor(2, 3, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	good := func([]float64) []bool { return []bool{true, true, true} }
	short := func([]float64) []bool { return []bool{true} }
	if got := MaskedGreedy(net, good)([]float64{0, 0, 0}); got[0] != 0 {
		t.Errorf("wrong observation size gave %v, want the default", got)
	}
	if got := MaskedGreedy(net, short)([]float64{0, 0}); got[0] != 0 {
		t.Errorf("wrong mask size gave %v, want the default", got)
	}
}
