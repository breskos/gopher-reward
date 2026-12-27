package dqn

import (
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/mask"
	"github.com/breskos/gopher-reward/transition"
)

// learner is the value function a run trains. The standard DQN network is
// plainLearner; the dueling, distributional and noisy variants are netLearner.
type learner interface {
	// greedy returns the allowed action with the highest value without noise;
	// a nil mask allows every action.
	greedy(obs []float64, m []bool) (int, error)
	// noisyAct returns the allowed action with the highest value under fresh
	// noise (noisy networks); without noise it is greedy.
	noisyAct(obs []float64, m []bool, rng *rand.Rand) (int, error)
	// learn makes one update on the batch with the given importance weights,
	// the target learner supplies the next values, and it returns one error per
	// transition for the priorities.
	learn(batch []transition.Transition, weights []float64, target learner, p learnParams) ([]float64, error)
	clone() learner
	// blend moves the learner a share tau towards src.
	blend(src learner, tau float64) error
	// export returns the network with one output per action (folded for the variants).
	export() (*nn.Network, error)
}

// learnParams are the settings of one update.
type learnParams struct {
	// gamma is the discount of the stored returns, Gamma to the power NSteps.
	gamma  float64
	step   nn.Step
	rng    *rand.Rand
	double bool
	huber  float64
	// mask returns the allowed actions of a state; nil allows every action. The
	// next state's mask bounds the maximum of the target.
	mask func(obs []float64) []bool
}

// newLearner builds the learner of the configuration.
func newLearner(cfg Config, inputs, actions int, rng *rand.Rand) (learner, error) {
	if cfg.variant() {
		return newNetLearner(cfg, inputs, actions, rng)
	}
	q, err := nn.New(nn.Config{
		Inputs:           inputs,
		Hidden:           cfg.Hidden,
		Outputs:          actions,
		HiddenActivation: nn.ReLU,
		OutputActivation: nn.Linear,
		Rand:             rng,
	})
	if err != nil {
		return nil, fmt.Errorf("dqn: network: %w", err)
	}
	return &plainLearner{q: q, pred: infer.NewCache()}, nil
}

// plainLearner is the standard DQN: one network with one output per action.
type plainLearner struct {
	q    *nn.Network
	pred *infer.Cache // single-observation predictions, without allocating
}

func (p *plainLearner) greedy(obs []float64, m []bool) (int, error) {
	qs, err := p.pred.Predict(p.q, obs)
	if err != nil {
		return 0, err
	}
	mask.Apply(qs, m)
	return argmax(qs), nil
}

func (p *plainLearner) noisyAct(obs []float64, m []bool, _ *rand.Rand) (int, error) {
	return p.greedy(obs, m)
}

func (p *plainLearner) clone() learner {
	return &plainLearner{q: p.q.Clone(), pred: infer.NewCache()}
}

func (p *plainLearner) blend(src learner, tau float64) error {
	s, ok := src.(*plainLearner)
	if !ok {
		return errors.New("dqn: blend of different learners")
	}
	return p.q.Blend(s.q, tau)
}

func (p *plainLearner) export() (*nn.Network, error) {
	return p.q, nil
}

// learn is the one-step update of standard DQN: the target of the action taken
// is the reward plus the discounted value of the next state, from the target
// network, or from the online network's choice with the double estimate.
func (p *plainLearner) learn(batch []transition.Transition, weights []float64, target learner, lp learnParams) ([]float64, error) {
	t, ok := target.(*plainLearner)
	if !ok {
		return nil, errors.New("dqn: target of a different learner")
	}
	n := len(batch)
	xs := make([][]float64, n)
	acts := make([]int, n)
	targets := make([]float64, n)
	for i, tr := range batch {
		xs[i] = tr.State
		acts[i] = int(tr.Action[0])
		var qNextOnline []float64
		var err error
		var nextMask []bool
		if lp.mask != nil && !tr.Done {
			nextMask = lp.mask(tr.NextState)
		}
		if lp.double && !tr.Done {
			qNextOnline, err = p.pred.Predict(p.q, tr.NextState)
			if err != nil {
				return nil, err
			}
			mask.Apply(qNextOnline, nextMask)
		}
		var qNextTarget []float64
		if !tr.Done {
			qNextTarget, err = p.pred.Predict(t.q, tr.NextState)
			if err != nil {
				return nil, err
			}
			mask.Apply(qNextTarget, nextMask)
		}
		targets[i] = tdTarget(tr.Reward, tr.Done, lp.gamma, qNextOnline, qNextTarget, lp.double)
	}

	errs := make([]float64, n)
	grad := func(k int, y, dz []float64) float64 {
		e := y[acts[k]] - targets[k]
		errs[k] = e
		g, loss := huberGradient(e, lp.huber)
		// Only the Q-value of the action taken has an error; the others get no gradient.
		dz[acts[k]] = weights[k] * g
		return weights[k] * loss
	}
	if _, err := p.q.TrainBatchGradient(xs, grad, lp.step); err != nil {
		return nil, fmt.Errorf("dqn: update: %w", err)
	}
	return errs, nil
}
