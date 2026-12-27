package offline

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// ContinuousConfig configures TrainContinuousIQL. Zero fields take the defaults.
type ContinuousConfig struct {
	// Hidden holds the neurons of each hidden layer, ReLU. Default {64, 64}.
	Hidden []int
	// Gamma is the discount factor. Default 0.99.
	Gamma float64
	// Tau moves the target critics towards the critics after every step. Default 0.005.
	Tau float64
	// LearningRate is the Adam step size. Default 3e-4.
	LearningRate float64
	// BatchSize is the number of transitions per step. Default 256.
	BatchSize int
	// TotalSteps is the number of gradient steps. Default 50,000.
	TotalSteps int
	// Expectile is the expectile of the value function, in (0.5, 1). Default 0.7.
	Expectile float64
	// Temperature is the inverse temperature of the advantage weights. Default 3.
	Temperature float64
	// Seed drives the initialization and the sampling.
	Seed uint64
	// Progress, when not nil, is called every ReportEvery gradient steps and
	// after the last.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// gradient steps and passes it to OnCheckpoint. ResumeContinuousIQL continues the run.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

// ContinuousResult holds the policy learned from a log of continuous actions. The
// actor's outputs are squashed by tanh into the box.
type ContinuousResult struct {
	Actor         *nn.Network
	Center, Scale []float64
	Steps         int
}

// Policy returns the policy to deploy, in the form eval.Run takes; it is Act.
func (r *ContinuousResult) Policy() eval.Policy { return r.Act }

// Act returns the action of the actor in obs, inside the box.
func (r *ContinuousResult) Act(obs []float64) []float64 {
	y, err := r.Actor.Predict(obs)
	if err != nil {
		return make([]float64, len(r.Scale))
	}
	a := make([]float64, len(y))
	for j := range y {
		a[j] = r.Center[j] + r.Scale[j]*math.Tanh(y[j])
	}
	return a
}

// TrainContinuousIQL learns a policy for a Box from the log alone (Kostrikov et al.,
// 2022). Two critics learn Q(s,a) by the TD error towards r + γV(s'), where the
// value V(s) is the expectile of the target critics' values of the logged actions,
// so the values never query an action outside the log. The policy follows the
// advantage-weighted regression onto the logged actions, with weights
// exp(β(Q − V)) capped at 100.
func TrainContinuousIQL(ctx context.Context, data []transition.Transition, box space.Box, cfg ContinuousConfig) (*ContinuousResult, error) {
	return trainContinuousIQL(ctx, data, box, cfg, nil)
}

// ResumeContinuousIQL continues the run of the checkpoint on the same log with
// the same configuration, and gives the same result as a run that was never
// interrupted.
func ResumeContinuousIQL(ctx context.Context, data []transition.Transition, box space.Box, cfg ContinuousConfig, from *Checkpoint) (*ContinuousResult, error) {
	if from == nil {
		return nil, errors.New("offline: a resume needs a checkpoint; use TrainContinuousIQL to start a run")
	}
	return trainContinuousIQL(ctx, data, box, cfg, from)
}

func trainContinuousIQL(ctx context.Context, data []transition.Transition, box space.Box, cfg ContinuousConfig, from *Checkpoint) (*ContinuousResult, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	if len(data) == 0 {
		return nil, errors.New("offline: the log is empty; pass at least one logged transition")
	}
	dim := box.Dim()
	d := len(data[0].State)
	if err := checkBox(data, dim); err != nil {
		return nil, err
	}
	low, high := box.Low(), box.High()
	center := make([]float64, dim)
	scale := make([]float64, dim)
	for j := range dim {
		center[j] = (low[j] + high[j]) / 2
		scale[j] = (high[j] - low[j]) / 2
		if !(scale[j] > 0) {
			return nil, fmt.Errorf("offline: action dimension %d has an empty range; its low and high bounds must differ", j)
		}
	}
	src := rand.NewPCG(cfg.Seed, 11)
	rng := rand.New(src)
	actor, err := newNet(d, cfg.Hidden, dim, rng)
	if err != nil {
		return nil, err
	}
	var qs, qts [2]*nn.Network
	for i := range qs {
		// The actor accepted d inputs, dim >= 1 and the hidden layers, so d+dim inputs do too.
		qs[i], err = newNet(d+dim, cfg.Hidden, 1, rng)
		must.OK(err)
		qts[i] = qs[i].Clone()
	}
	v, err := newNet(d, cfg.Hidden, 1, rng) // the actor accepted the same hidden layers and inputs
	must.OK(err)
	stepQ := [2]nn.Step{stepOfCont(cfg, rng), stepOfCont(cfg, rng)}
	stepV, stepPi := stepOfCont(cfg, rng), stepOfCont(cfg, rng)
	ses, err := newSession("iql-continuous", cfg.TotalSteps, cfg.Progress, cfg.CheckpointEvery, cfg.OnCheckpoint, src, from,
		[]*nn.Network{actor, qs[0], qs[1], qts[0], qts[1], v}, []*nn.Step{&stepQ[0], &stepQ[1], &stepV, &stepPi}, nil)
	if err != nil {
		return nil, err
	}
	for range ses.each() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		idx := batch(rng, len(data), cfg.BatchSize)
		xs := make([][]float64, len(idx))
		xa := make([][]float64, len(idx))
		states := make([][]float64, len(idx))
		for k, i := range idx {
			t := data[i]
			states[k] = t.State
			xs[k] = t.State
			xa[k] = append(append([]float64(nil), t.State...), t.Action...)
		}

		// V: expectile of the smaller target critic at the logged action.
		qTarget := make([]float64, len(idx))
		for k := range idx {
			a := math.Min(qOf(qts[0], xa[k]), qOf(qts[1], xa[k]))
			qTarget[k] = a
		}
		vGrad := func(k int, y, dz []float64) float64 {
			u := qTarget[k] - y[0]
			w := cfg.Expectile
			if u < 0 {
				w = 1 - cfg.Expectile
			}
			dz[0] = -2 * w * u
			return w * u * u
		}
		if _, err := v.TrainBatchGradient(xs, vGrad, stepV); err != nil {
			return nil, fmt.Errorf("offline: iql value: %w", err)
		}

		// Q: the TD error towards r + γ·V(s') for both critics.
		ys := make([]float64, len(idx))
		for k, i := range idx {
			t := data[i]
			ys[k] = t.Reward
			if t.Done {
				continue
			}
			vn, err := v.Predict(t.NextState)
			must.OK(err)
			ys[k] += cfg.Gamma * vn[0]
		}
		for c := range qs {
			qGrad := func(k int, y, dz []float64) float64 {
				e := y[0] - ys[k]
				dz[0] = e
				return 0.5 * e * e
			}
			if _, err := qs[c].TrainBatchGradient(xa, qGrad, stepQ[c]); err != nil {
				return nil, fmt.Errorf("offline: iql critic: %w", err)
			}
		}
		for c := range qs {
			must.OK(qts[c].Blend(qs[c], cfg.Tau)) // cfg.Tau is in (0, 1]
		}

		// Actor: advantage-weighted regression onto the logged actions.
		weights := make([]float64, len(idx))
		for k := range idx {
			vs, err := v.Predict(xs[k])
			must.OK(err)
			weights[k] = math.Min(math.Exp(cfg.Temperature*(qTarget[k]-vs[0])), 100)
		}
		piGrad := func(k int, y, dz []float64) float64 {
			var loss float64
			logged := data[idx[k]].Action
			for j := range dz {
				t := math.Tanh(y[j])
				a := center[j] + scale[j]*t
				e := a - logged[j]
				dz[j] = 2 * weights[k] * e * scale[j] * (1 - t*t)
				loss += weights[k] * e * e
			}
			return loss
		}
		if _, err := actor.TrainBatchGradient(states, piGrad, stepPi); err != nil {
			return nil, fmt.Errorf("offline: iql actor: %w", err)
		}
	}
	if ses.err != nil {
		return nil, ses.err
	}
	return &ContinuousResult{Actor: actor, Center: center, Scale: scale, Steps: cfg.TotalSteps}, nil
}

// qOf returns the critic's value of the input x.
func qOf(q *nn.Network, x []float64) float64 {
	out, err := q.Predict(x) // x is built from the states and actions checked above
	must.OK(err)
	return out[0]
}

func stepOfCont(cfg ContinuousConfig, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: 10, Rand: rng}
}

func (c ContinuousConfig) withDefaults() (ContinuousConfig, error) {
	if err := checkCheckpoints(c.CheckpointEvery, c.OnCheckpoint); err != nil {
		return c, err
	}
	if c.Hidden == nil {
		c.Hidden = []int{64, 64}
	}
	defaultFloat(&c.Gamma, 0.99)
	defaultFloat(&c.Tau, 0.005)
	defaultFloat(&c.LearningRate, 3e-4)
	defaultInt(&c.BatchSize, 256)
	defaultInt(&c.TotalSteps, 50_000)
	defaultFloat(&c.Expectile, 0.7)
	defaultFloat(&c.Temperature, 3)
	if !(c.Gamma > 0 && c.Gamma <= 1) || !(c.Tau > 0 && c.Tau <= 1) || !(c.LearningRate > 0) || c.BatchSize < 1 || c.TotalSteps < 1 {
		return c, errors.New("offline: Gamma must be in (0, 1], Tau in (0, 1], and LearningRate, BatchSize and TotalSteps positive")
	}
	if !(c.Expectile > 0.5 && c.Expectile < 1) || c.Temperature < 0 {
		return c, errors.New("offline: Expectile must be in (0.5, 1), 0.7 is the usual value, and Temperature must not be negative")
	}
	return c, nil
}
