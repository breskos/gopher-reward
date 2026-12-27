package offline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// MARWILConfig configures advantage-weighted behaviour cloning. Zero fields
// take the defaults given below.
type MARWILConfig struct {
	// Hidden holds the neurons of each hidden layer of the policy and of the
	// value network, ReLU. Default {64, 64}.
	Hidden []int
	// TotalSteps is the number of gradient steps. Default 5,000.
	TotalSteps int
	// BatchSize is the number of transitions per step. Default 128.
	BatchSize int
	// LearningRate is the Adam step size of both networks. Default 1e-3.
	LearningRate float64
	// Gamma is the discount of the returns the value network is fitted to.
	// Default 0.99.
	Gamma float64
	// Beta scales the advantage in the weight exp(β·A/c). Zero selects 1; a
	// negative value is rejected. Beta near zero gives behaviour cloning.
	Beta float64
	// NormRate is the rate of the moving average of the squared advantage,
	// whose square root c normalizes the advantage. Default 0.01.
	NormRate float64
	// MaxWeight caps the weight of a transition, so that a few large advantages
	// do not dominate the policy update. Default 20.
	MaxWeight float64
	// Seed drives the initialization and the sampling.
	Seed uint64
	// Progress, when not nil, is called every ReportEvery gradient steps and
	// after the last.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// gradient steps and passes it to OnCheckpoint. ResumeMARWIL continues the run.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

func (c MARWILConfig) withDefaults() (MARWILConfig, error) {
	if err := checkCheckpoints(c.CheckpointEvery, c.OnCheckpoint); err != nil {
		return c, err
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	defaultInt(&c.TotalSteps, 5000)
	defaultInt(&c.BatchSize, 128)
	defaultFloat(&c.LearningRate, 1e-3)
	defaultFloat(&c.Gamma, 0.99)
	defaultFloat(&c.Beta, 1)
	defaultFloat(&c.NormRate, 0.01)
	defaultFloat(&c.MaxWeight, 20)
	switch {
	case c.TotalSteps < 1 || c.BatchSize < 1 || !(c.LearningRate > 0):
		return c, errors.New("offline: MARWIL needs positive TotalSteps, BatchSize and LearningRate; set them to the number of updates, the minibatch size and the step size")
	case !(c.Gamma >= 0 && c.Gamma <= 1):
		return c, fmt.Errorf("offline: MARWIL Gamma %v outside [0, 1]; use 0.99 for long episodes", c.Gamma)
	case !(c.Beta > 0) || math.IsInf(c.Beta, 0):
		return c, fmt.Errorf("offline: MARWIL Beta %v must be positive and finite; use 1, or behaviour cloning for 0", c.Beta)
	case !(c.NormRate > 0 && c.NormRate <= 1):
		return c, fmt.Errorf("offline: MARWIL NormRate %v outside (0, 1]; use 0.01", c.NormRate)
	case !(c.MaxWeight >= 1) || math.IsInf(c.MaxWeight, 0):
		return c, fmt.Errorf("offline: MARWIL MaxWeight %v must be finite and at least 1; use 20", c.MaxWeight)
	}
	return c, nil
}

// MARWIL learns a policy from a log by behaviour cloning in which every
// transition is weighted by exp(β·A/c): A is the advantage of the logged action,
// the discounted return of the rest of its episode minus a value network fitted
// to those returns, and c is the square root of a moving average of A². Actions
// that led to more than the log's average are imitated more, so a log with good
// and bad decisions gives a policy better than its average. Wang et al. (2018)
// call this monotonic advantage re-weighted imitation learning.
//
// The log must be in the order it was played: an episode ends at a transition
// with Done set, or where the next transition does not start from its next
// state (a truncated episode, whose return is the sum of the rewards seen). For
// discrete actions the policy is a softmax over the actions, fitted by weighted
// cross-entropy; for a Box it is a deterministic action fitted by weighted least
// squares. The result is a [Cloned] policy, as from [BehaviourCloning].
func MARWIL(ctx context.Context, data []transition.Transition, as space.Space, cfg MARWILConfig) (*Cloned, error) {
	return marwil(ctx, data, as, cfg, nil)
}

// ResumeMARWIL continues the run of the checkpoint on the same log with the
// same configuration, and gives the same policy as a run that was never
// interrupted.
func ResumeMARWIL(ctx context.Context, data []transition.Transition, as space.Space, cfg MARWILConfig, from *Checkpoint) (*Cloned, error) {
	if from == nil {
		return nil, errors.New("offline: a resume needs a checkpoint; use MARWIL to start a run")
	}
	return marwil(ctx, data, as, cfg, from)
}

func marwil(ctx context.Context, data []transition.Transition, as space.Space, cfg MARWILConfig, from *Checkpoint) (*Cloned, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	var outputs int
	var discrete bool
	var low, high []float64
	switch s := as.(type) {
	case space.Discrete:
		if _, err := checkDiscrete(data, s.N()); err != nil {
			return nil, err
		}
		outputs, discrete = s.N(), true
	case space.Box:
		if err := checkBox(data, s.Dim()); err != nil {
			return nil, err
		}
		outputs, low, high = s.Dim(), s.Low(), s.High()
	default:
		return nil, fmt.Errorf("offline: unsupported action space %T; MARWIL takes a Discrete or a Box action space", as)
	}
	returns := episodeReturns(data, cfg.Gamma)
	src := rand.NewPCG(cfg.Seed, 13)
	rng := rand.New(src)
	d := len(data[0].State)
	policy, err := newNet(d, cfg.Hidden, outputs, rng)
	if err != nil {
		return nil, err
	}
	value, err := newNet(d, cfg.Hidden, 1, rng)
	if err != nil {
		return nil, err
	}
	bc := BCConfig{LearningRate: cfg.LearningRate}
	polStep, valStep := newStep(bc, rng), newStep(bc, rng)
	sqAdv := math.NaN() // the moving average of A²; set by the first batch
	weights := make([]float64, cfg.BatchSize)
	kind := "marwil-box"
	if discrete {
		kind = "marwil-discrete"
	}
	ses, err := newSession(kind, cfg.TotalSteps, cfg.Progress, cfg.CheckpointEvery, cfg.OnCheckpoint, src, from,
		[]*nn.Network{policy, value}, []*nn.Step{&polStep, &valStep}, []*float64{&sqAdv})
	if err != nil {
		return nil, err
	}
	for range ses.each() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx := batch(rng, len(data), cfg.BatchSize)
		xs := make([][]float64, len(idx))
		for k, i := range idx {
			xs[k] = data[i].State
		}
		// The advantages under the current value network, before its update.
		var meanSq float64
		for k, i := range idx {
			v, err := value.Predict(xs[k])
			if err != nil {
				return nil, fmt.Errorf("offline: MARWIL value: %w", err)
			}
			weights[k] = returns[i] - v[0]
			meanSq += weights[k] * weights[k]
		}
		meanSq /= float64(len(idx))
		if math.IsNaN(sqAdv) {
			sqAdv = meanSq
		} else {
			sqAdv += cfg.NormRate * (meanSq - sqAdv)
		}
		scale := math.Sqrt(sqAdv) + 1e-8
		for k := range idx {
			weights[k] = math.Min(math.Exp(cfg.Beta*weights[k]/scale), cfg.MaxWeight)
		}

		valGrad := func(k int, y, dz []float64) float64 {
			e := y[0] - returns[idx[k]]
			dz[0] = e
			return 0.5 * e * e
		}
		if _, err := value.TrainBatchGradient(xs, valGrad, valStep); err != nil {
			return nil, fmt.Errorf("offline: MARWIL value: %w", err)
		}
		var polGrad func(k int, y, dz []float64) float64
		if discrete {
			polGrad = func(k int, y, dz []float64) float64 {
				p := softmax(y)
				a := int(data[idx[k]].Action[0])
				w := weights[k]
				for b := range dz {
					dz[b] = w * p[b]
				}
				dz[a] -= w
				return -w * logOf(p[a])
			}
		} else {
			polGrad = func(k int, y, dz []float64) float64 {
				var loss float64
				a := data[idx[k]].Action
				w := weights[k]
				for j := range dz {
					e := y[j] - a[j]
					dz[j] = w * e
					loss += 0.5 * w * e * e
				}
				return loss
			}
		}
		if _, err := policy.TrainBatchGradient(xs, polGrad, polStep); err != nil {
			return nil, fmt.Errorf("offline: MARWIL policy: %w", err)
		}
	}
	if ses.err != nil {
		return nil, ses.err
	}
	return &Cloned{Net: policy, discrete: discrete, low: low, high: high}, nil
}

// episodeReturns returns the discounted return from every transition to the
// end of its episode. An episode ends at Done, or where the next transition
// does not continue from its next state.
func episodeReturns(data []transition.Transition, gamma float64) []float64 {
	out := make([]float64, len(data))
	g := 0.0
	for i := len(data) - 1; i >= 0; i-- {
		end := data[i].Done || i == len(data)-1 || !slices.Equal(data[i].NextState, data[i+1].State)
		if end {
			g = 0
		}
		g = data[i].Reward + gamma*g
		out[i] = g
	}
	return out
}
