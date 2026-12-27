package pg

import (
	"errors"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/rollout"
)

// Intrinsic gives the policy a value head of its own for an intrinsic reward,
// such as the exploration bonus of rnd.WrapIntrinsic, which the environment
// reports apart from its reward (see [env.IntrinsicReporter]). A second critic
// predicts the intrinsic return, and the policy is trained on the advantage
// A_reward + Coef·A_intrinsic (Burda et al. 2019).
//
// Adding a bonus to the reward makes every learner explore, but it also makes
// ending an episode costly: the bonuses the episode would still collect are
// lost, also at the goal. By default the intrinsic return here is not
// episodic: it goes on across the end of an episode, so the policy is not
// kept from ending one.
type Intrinsic struct {
	// Coef weighs the intrinsic advantage against the reward's. Zero takes 0.5;
	// the paper weighs the two 2 to 1.
	Coef float64
	// Gamma is the discount of the intrinsic return, in (0, 1]. Zero takes 0.99.
	Gamma float64
	// Episodic ends the intrinsic return with the episode, as the reward's.
	Episodic bool
}

func (c Intrinsic) withDefaults() (Intrinsic, error) {
	if c.Coef == 0 {
		c.Coef = 0.5
	}
	if c.Gamma == 0 {
		c.Gamma = 0.99
	}
	if !(c.Coef > 0) || math.IsInf(c.Coef, 0) {
		return c, errors.New("pg: Intrinsic.Coef must be positive and finite; 0.5 is the default")
	}
	if !(c.Gamma > 0 && c.Gamma <= 1) {
		return c, errors.New("pg: Intrinsic.Gamma must be in (0, 1]; 0.99 is the default")
	}
	return c, nil
}

// intrinsic holds the state of the intrinsic value head during a run.
type intrinsic struct {
	cfg     Intrinsic
	rep     env.IntrinsicReporter
	critic  *nn.Network
	step    nn.Step
	buf     rollout.Buffer
	targets []float64 // the intrinsic returns of the rollout, set by combine
	sum     float64   // the intrinsic rewards of the rollout
}

// value returns the intrinsic critic's prediction for obs.
func (h *intrinsic) value(pred *infer.Cache, obs []float64) (float64, error) {
	out, err := pred.Predict(h.critic, obs)
	if err != nil {
		return 0, err
	}
	return out[0], nil
}

// add records one step with its intrinsic reward and the intrinsic values of
// the step and of the next observation. Without Episodic the step never ends
// the intrinsic return.
func (h *intrinsic) add(s rollout.Step, r, value, next float64, done bool) error {
	s.Reward, s.Value, s.NextValue = r, value, next
	s.Done = h.cfg.Episodic && done
	h.sum += r
	return h.buf.Add(s)
}

// combine adds Coef times the intrinsic advantages to adv and keeps the
// intrinsic returns for the critic. It returns the mean intrinsic reward per
// step of the rollout.
func (h *intrinsic) combine(lambda float64, adv []float64) (float64, error) {
	a, err := h.buf.GAE(h.cfg.Gamma, lambda)
	if err != nil {
		return 0, err
	}
	if len(a.Advantage) != len(adv) {
		return 0, errors.New("pg: the intrinsic and reward rollouts differ in length")
	}
	for i := range adv {
		adv[i] += h.cfg.Coef * a.Advantage[i]
	}
	h.targets = a.Return
	m := h.sum / float64(len(adv))
	h.sum = 0
	return m, nil
}

// fit trains the intrinsic critic on the rollout and empties it.
func (h *intrinsic) fit(epochs, miniBatch int, rng *rand.Rand) error {
	err := fitValues(h.critic, h.step, h.buf.Steps(), h.targets, epochs, miniBatch, rng)
	h.buf.Reset()
	return err
}
