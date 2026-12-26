package envs

import (
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
)

// Bandit is a multi-armed bandit with Bernoulli rewards: pulling arm k yields 1
// with probability probs[k] and 0 otherwise. Every episode is one pull. The
// observation is always 0 (a single state). The best arm is known: it is the
// one with the highest probability.
//
// The default reward is the drawn value (Outcome["draw"]). A bandit created with
// [NewDriftingBandit] switches to other probabilities at a known step.
type Bandit struct {
	before   []float64
	after    []float64
	changeAt int
	r        reward.Reward
	rng      *rand.Rand
	steps    int
	ready    bool
	finished bool
	obsSpace space.Discrete
	actSpace space.Discrete
}

var drawReward = reward.Func(func(c reward.Context) float64 { return c.Outcome["draw"] })

// NewBandit returns a bandit with the arm probabilities probs. Each probability
// must be in [0, 1] and there must be at least one arm. r is the reward, or nil
// for the drawn value.
func NewBandit(probs []float64, r reward.Reward) (*Bandit, error) {
	if err := checkProbs(probs); err != nil {
		return nil, err
	}
	return newBandit(probs, nil, -1, r)
}

// NewDriftingBandit returns a bandit whose arm probabilities are before for the
// first changeAt steps and after from then on. Steps are counted over all
// episodes since the bandit was created, so the change is at a known point in
// the stream of pulls. before and after must have the same length.
func NewDriftingBandit(before, after []float64, changeAt int, r reward.Reward) (*Bandit, error) {
	if err := checkProbs(before); err != nil {
		return nil, err
	}
	if err := checkProbs(after); err != nil {
		return nil, err
	}
	if len(before) != len(after) {
		return nil, fmt.Errorf("envs: drifting bandit has %d arms before and %d after; both lists need one probability per arm", len(before), len(after))
	}
	if changeAt < 0 {
		return nil, fmt.Errorf("envs: changeAt must not be negative, got %d; it is the step at which the arms change", changeAt)
	}
	return newBandit(before, after, changeAt, r)
}

func newBandit(before, after []float64, changeAt int, r reward.Reward) (*Bandit, error) {
	act, err := space.NewDiscrete(len(before))
	if err != nil {
		return nil, err
	}
	obs, err := space.NewDiscrete(1)
	must.OK(err) // the bounds are constants
	return &Bandit{
		before:   append([]float64(nil), before...),
		after:    append([]float64(nil), after...),
		changeAt: changeAt,
		r:        orDefault(r, drawReward),
		obsSpace: obs,
		actSpace: act,
	}, nil
}

// ObservationSpace returns Discrete(1).
func (b *Bandit) ObservationSpace() space.Space { return b.obsSpace }

// ActionSpace returns Discrete(number of arms).
func (b *Bandit) ActionSpace() space.Space { return b.actSpace }

// Reset starts a new episode. Every episode ends after one pull.
func (b *Bandit) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	b.rng = rng
	b.ready = true
	b.finished = false
	return []float64{0}, nil
}

// Step pulls the arm given by action and draws its reward.
func (b *Bandit) Step(action []float64) (env.Step, error) {
	if !b.ready {
		return env.Step{}, env.ErrNotReset
	}
	if b.finished {
		return env.Step{}, env.ErrEpisodeOver
	}
	if !b.actSpace.Contains(action) {
		return env.Step{}, fmt.Errorf("%w: %v", env.ErrInvalidAction, action)
	}

	probs := b.current()
	draw := 0.0
	if b.rng.Float64() < probs[int(action[0])] {
		draw = 1
	}
	b.steps++
	b.finished = true

	r := b.r.Score(reward.Context{
		State:     []float64{0},
		Action:    action,
		NextState: []float64{0},
		Done:      true,
		Outcome:   map[string]float64{"draw": draw},
	})
	return env.Step{Observation: []float64{0}, Reward: r, Terminated: true}, nil
}

// BestArm returns the arm with the highest probability at the next pull. Ties
// go to the lowest index.
func (b *Bandit) BestArm() int {
	probs := b.current()
	best := 0
	for k, p := range probs {
		if p > probs[best] {
			best = k
		}
	}
	return best
}

// Probabilities returns a copy of the arm probabilities at the next pull.
func (b *Bandit) Probabilities() []float64 {
	return append([]float64(nil), b.current()...)
}

func (b *Bandit) current() []float64 {
	if b.changeAt >= 0 && b.steps >= b.changeAt {
		return b.after
	}
	return b.before
}

func checkProbs(probs []float64) error {
	if len(probs) == 0 {
		return errors.New("envs: a bandit needs at least one arm; pass one success probability per arm")
	}
	for k, p := range probs {
		if !(p >= 0 && p <= 1) {
			return fmt.Errorf("envs: probability of arm %d is %v, must be in [0, 1]; it is the chance that pulling the arm pays 1", k, p)
		}
	}
	return nil
}
