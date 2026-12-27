package offline

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// BCConfig configures behaviour cloning. Zero fields take the defaults given below.
type BCConfig struct {
	// Hidden holds the neurons of each hidden layer, ReLU. Default {64, 64}.
	Hidden []int
	// TotalSteps is the number of gradient steps. Default 5,000.
	TotalSteps int
	// BatchSize is the number of transitions per step. Default 128.
	BatchSize int
	// LearningRate is the Adam step size. Default 1e-3.
	LearningRate float64
	// Seed drives the initialization and the sampling.
	Seed uint64
	// Progress, when not nil, is called every ReportEvery gradient steps and
	// after the last.
	Progress func(Iteration)
	// CheckpointEvery, when positive, takes a checkpoint after every that many
	// gradient steps and passes it to OnCheckpoint. ResumeBehaviourCloning continues the run.
	CheckpointEvery int
	// OnCheckpoint receives the checkpoints; an error it returns ends the run
	// and is returned. It must be set when CheckpointEvery is positive.
	OnCheckpoint func(*Checkpoint) error
}

// Cloned is a policy copied from the log. For discrete actions it holds the
// logits of the actions (Probs turns them into probabilities); for a Box it holds
// the action, clipped to the box.
type Cloned struct {
	// Net maps an observation to the logits (discrete) or to the action (Box).
	Net      *nn.Network
	discrete bool
	low      []float64
	high     []float64
}

// BehaviourCloning fits a policy to the actions of the log by maximum likelihood
// (discrete: cross-entropy) or least squares (Box). It is the baseline of the
// offline algorithms: a learned value has to beat it on the same log.
func BehaviourCloning(ctx context.Context, data []transition.Transition, as space.Space, cfg BCConfig) (*Cloned, error) {
	return behaviourCloning(ctx, data, as, cfg, nil)
}

// ResumeBehaviourCloning continues the run of the checkpoint on the same log with
// the same configuration, and gives the same policy as a run that was never
// interrupted.
func ResumeBehaviourCloning(ctx context.Context, data []transition.Transition, as space.Space, cfg BCConfig, from *Checkpoint) (*Cloned, error) {
	if from == nil {
		return nil, errors.New("offline: a resume needs a checkpoint; use BehaviourCloning to start a run")
	}
	return behaviourCloning(ctx, data, as, cfg, from)
}

func behaviourCloning(ctx context.Context, data []transition.Transition, as space.Space, cfg BCConfig, from *Checkpoint) (*Cloned, error) {
	if cfg.TotalSteps == 0 {
		cfg.TotalSteps = 5000
	}
	if cfg.Hidden == nil {
		cfg.Hidden = []int{64, 64}
	}
	defaultInt(&cfg.BatchSize, 128)
	defaultFloat(&cfg.LearningRate, 1e-3)
	if cfg.TotalSteps < 1 || cfg.BatchSize < 1 || !(cfg.LearningRate > 0) {
		return nil, cfgerr.Wrap(ErrConfig, errors.New("offline: TotalSteps, BatchSize and LearningRate must be positive; set them to the number of updates, the minibatch size and the step size"))
	}
	if err := checkCheckpoints(cfg.CheckpointEvery, cfg.OnCheckpoint); err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	src := rand.NewPCG(cfg.Seed, 11)
	rng := rand.New(src)
	start := func(kind string, net *nn.Network, step *nn.Step) (*session, error) {
		return newSession(kind, cfg.TotalSteps, cfg.Progress, cfg.CheckpointEvery, cfg.OnCheckpoint, src, from,
			[]*nn.Network{net}, []*nn.Step{step}, nil)
	}
	switch s := as.(type) {
	case space.Discrete:
		d, err := checkDiscrete(data, s.N())
		if err != nil {
			return nil, err
		}
		net, err := newNet(d, cfg.Hidden, s.N(), rng)
		if err != nil {
			return nil, err
		}
		step := newStep(cfg, rng)
		ses, err := start("bc-discrete", net, &step)
		if err != nil {
			return nil, err
		}
		for range ses.each() {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			idx := batch(rng, len(data), cfg.BatchSize)
			xs := make([][]float64, len(idx))
			acts := make([]int, len(idx))
			for k, i := range idx {
				xs[k] = data[i].State
				acts[k] = int(data[i].Action[0])
			}
			grad := func(k int, y, dz []float64) float64 {
				p := softmax(y)
				for b := range dz {
					dz[b] = p[b]
				}
				dz[acts[k]] -= 1
				return -logOf(p[acts[k]])
			}
			if _, err := net.TrainBatchGradient(xs, grad, step); err != nil {
				return nil, fmt.Errorf("offline: behaviour cloning: %w", err)
			}
		}
		if ses.err != nil {
			return nil, ses.err
		}
		return &Cloned{Net: net, discrete: true}, nil
	case space.Box:
		dim := s.Dim()
		if err := checkBox(data, dim); err != nil {
			return nil, err
		}
		d := len(data[0].State)
		net, err := newNet(d, cfg.Hidden, dim, rng)
		if err != nil {
			return nil, err
		}
		step := newStep(cfg, rng)
		ses, err := start("bc-box", net, &step)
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
			grad := func(k int, y, dz []float64) float64 {
				var loss float64
				a := data[idx[k]].Action
				for j := range dz {
					e := y[j] - a[j]
					dz[j] = e
					loss += 0.5 * e * e
				}
				return loss
			}
			if _, err := net.TrainBatchGradient(xs, grad, step); err != nil {
				return nil, fmt.Errorf("offline: behaviour cloning: %w", err)
			}
		}
		if ses.err != nil {
			return nil, ses.err
		}
		return &Cloned{Net: net, low: s.Low(), high: s.High()}, nil
	default:
		return nil, fmt.Errorf("offline: unsupported action space %T; behaviour cloning takes a Discrete or a Box action space", as)
	}
}

// Probs returns the probabilities of the actions in obs. It is defined for
// discrete actions only.
func (c *Cloned) Probs(obs []float64) ([]float64, error) {
	if !c.discrete {
		return nil, errors.New("offline: Probs needs discrete actions; the probabilities are over a Discrete action space")
	}
	z, err := c.Net.Predict(obs)
	if err != nil {
		return nil, err
	}
	return softmax(z), nil
}

// Act returns the action of the cloned policy in obs: the most probable action
// for discrete actions (as a one-element slice), the clipped output for a Box.
func (c *Cloned) Act(obs []float64) ([]float64, error) {
	out, err := c.Net.Predict(obs)
	if err != nil {
		return nil, err
	}
	if c.discrete {
		return []float64{float64(argmax(out))}, nil
	}
	for j := range out {
		out[j] = min(max(out[j], c.low[j]), c.high[j])
	}
	return out, nil
}

// Policy returns the policy to deploy, in the form eval.Run takes: Act, with a
// nil action for an observation the network cannot take, which eval.Run
// reports as an error.
func (c *Cloned) Policy() eval.Policy {
	return func(obs []float64) []float64 {
		a, err := c.Act(obs)
		if err != nil {
			return nil
		}
		return a
	}
}

func checkBox(data []transition.Transition, dim int) error {
	if len(data) == 0 {
		return errors.New("offline: the log is empty; pass at least one logged transition")
	}
	d := len(data[0].State)
	for i, t := range data {
		if len(t.State) != d || len(t.NextState) != d {
			return fmt.Errorf("offline: transition %d has a state of length %d, want %d; every transition must have the same observation size", i, len(t.State), d)
		}
		if len(t.Action) != dim {
			return fmt.Errorf("offline: transition %d has %d action values, want %d; every transition must have the same action size", i, len(t.Action), dim)
		}
	}
	return nil
}

func newNet(inputs int, hidden []int, outputs int, rng *rand.Rand) (*nn.Network, error) {
	net, err := nn.New(nn.Config{
		Inputs: inputs, Hidden: hidden, Outputs: outputs,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rng,
	})
	if err != nil {
		return nil, fmt.Errorf("offline: network: %w", err)
	}
	return net, nil
}

func newStep(cfg BCConfig, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, ClipNorm: 10, Rand: rng}
}
