// Package gail implements generative adversarial imitation learning (Ho and
// Ermon, 2016). A discriminator learns to tell the expert's state-action pairs
// from the policy's; the policy is trained by a policy gradient method on the
// discriminator's reward −log(1 − D(s, a)), which is large where the policy
// looks like the expert. The policy learner is package pg, which is trained
// on the wrapped environment with its own rollouts and updates. The
// discriminator is updated after every rollout, in the progress callback of
// pg.Train.
//
// The environment's own reward is not used. Demonstrations are state-action
// pairs of an expert; Collect records them from a policy.
package gail

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/pg"
)

// Demonstrations are the expert's state-action pairs, in order.
type Demonstrations struct {
	Observations [][]float64
	Actions      [][]float64
}

// Len returns the number of pairs.
func (d Demonstrations) Len() int { return len(d.Observations) }

// Config configures the discriminator and the policy. The zero value of the
// discriminator fields takes the defaults given below.
type Config struct {
	// Policy configures the policy learner, pg.Train, with its Method and
	// TotalSteps required as in package pg. Its Progress, when not nil, is
	// called after every update, once the discriminator has been updated.
	Policy pg.Config
	// Hidden holds the neurons of each hidden layer of the discriminator.
	// Default {16}: a small discriminator, which the policy can still fool
	// while it learns; {64, 64} separated the expert at once and the policy
	// learned nothing on the pendulum.
	Hidden []int
	// DiscriminatorRate is the learning rate of the discriminator. Default 1e-3.
	DiscriminatorRate float64
	// DiscriminatorSteps is the number of discriminator updates after each
	// rollout. Default 10.
	DiscriminatorSteps int
	// Seed drives the discriminator's initialization and the sampling of the
	// expert pairs.
	Seed uint64
}

// Collect runs the policy for episodes episodes on the environment and records
// every state-action pair. The episodes end on their own terms or at the
// environment's time limit; an episode longer than maxSteps is an error.
func Collect(ctx context.Context, e env.Env, policy func(obs []float64) []float64, episodes int, seed uint64) (Demonstrations, error) {
	const maxSteps = 10000
	if episodes < 1 {
		return Demonstrations{}, errors.New("gail: Collect needs at least one episode; the expert's demonstrations come from Collect")
	}
	rng := rand.New(rand.NewPCG(seed, 1))
	var d Demonstrations
	for ep := 0; ep < episodes; ep++ {
		obs, err := e.Reset(rng)
		if err != nil {
			return Demonstrations{}, fmt.Errorf("gail: reset: %w", err)
		}
		for step := 0; ; step++ {
			if err := ctx.Err(); err != nil {
				return Demonstrations{}, err
			}
			if step >= maxSteps {
				return Demonstrations{}, fmt.Errorf("gail: an episode did not end within %d steps", maxSteps)
			}
			a := policy(obs)
			d.Observations = append(d.Observations, append([]float64(nil), obs...))
			d.Actions = append(d.Actions, append([]float64(nil), a...))
			st, err := e.Step(a)
			if err != nil {
				return Demonstrations{}, fmt.Errorf("gail: step: %w", err)
			}
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return d, nil
}

// Train runs GAIL: pg.Train on the environment with the discriminator's reward
// and the discriminator updated after every rollout. The demonstrations must
// match the environment's observation and action dimensions. The returned
// result holds the policy, as pg.Train returns it.
func Train(ctx context.Context, e env.Env, demos Demonstrations, cfg Config) (*pg.Result, error) {
	if e == nil {
		return nil, errors.New("gail: Train needs an environment")
	}
	if demos.Len() == 0 || len(demos.Actions) != demos.Len() {
		return nil, errors.New("gail: Train needs demonstrations with equal observation and action counts; call Collect with the expert first")
	}
	obsDim := e.ObservationSpace().Dim()
	actDim := e.ActionSpace().Dim()
	for i := range demos.Observations {
		if len(demos.Observations[i]) != obsDim || len(demos.Actions[i]) != actDim {
			return nil, fmt.Errorf("gail: demonstration %d has the wrong size", i)
		}
	}
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, 2))
	disc, err := newDiscriminator(obsDim+actDim, cfg.Hidden, rng)
	if err != nil {
		return nil, fmt.Errorf("gail: discriminator: %w", err)
	}
	wrapped := newImitation(e, disc, demos, cfg, rng)
	policy := cfg.Policy
	progress := policy.Progress
	policy.Progress = func(it pg.Iteration) {
		wrapped.update()
		if progress != nil {
			progress(it)
		}
	}
	res, err := pg.Train(ctx, wrapped, policy)
	if err != nil {
		return res, err
	}
	if wrapped.err != nil {
		return res, wrapped.err
	}
	return res, nil
}

func (c Config) withDefaults() (Config, error) {
	if c.Hidden == nil {
		c.Hidden = []int{16}
	}
	if c.DiscriminatorRate == 0 {
		c.DiscriminatorRate = 1e-3
	}
	if c.DiscriminatorSteps == 0 {
		c.DiscriminatorSteps = 10
	}
	switch {
	case !(c.DiscriminatorRate > 0) || math.IsInf(c.DiscriminatorRate, 0):
		return c, errors.New("gail: DiscriminatorRate must be positive and finite; 1e-3 is the default")
	case c.DiscriminatorSteps < 1:
		return c, errors.New("gail: DiscriminatorSteps must be positive; 10 is the default")
	}
	return c, nil
}

// imitation is the environment the policy learner sees: it records the
// state-action pairs of the rollout and returns the discriminator's reward.
type imitation struct {
	env.Env
	disc  *nn.Network
	demos Demonstrations
	cfg   Config
	rng   *rand.Rand
	step  nn.Step

	obs    []float64
	agentX [][]float64
	err    error
}

// newImitation returns the environment the policy learner sees, with one
// optimizer for the discriminator for the whole run: Adam keeps its moments in
// the optimizer, and a new one for every step would make each step the first,
// a step of the learning rate times the sign of the gradient.
func newImitation(e env.Env, disc *nn.Network, demos Demonstrations, cfg Config, rng *rand.Rand) *imitation {
	return &imitation{
		Env: e, disc: disc, demos: demos, cfg: cfg, rng: rng,
		step: nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.DiscriminatorRate, Rand: rng},
	}
}

func (im *imitation) Reset(rng *rand.Rand) ([]float64, error) {
	obs, err := im.Env.Reset(rng)
	if err != nil {
		return nil, err
	}
	im.obs = append(im.obs[:0], obs...)
	return obs, nil
}

func (im *imitation) Step(action []float64) (env.Step, error) {
	if im.err != nil {
		return env.Step{}, im.err
	}
	x := joint(im.obs, action)
	im.agentX = append(im.agentX, x)
	st, err := im.Env.Step(action)
	if err != nil {
		return st, err
	}
	z, err := im.disc.Predict(x)
	if err != nil {
		return st, fmt.Errorf("gail: discriminator: %w", err)
	}
	st.Reward = softplus(z[0])
	im.obs = append(im.obs[:0], st.Observation...)
	return st, nil
}

// update trains the discriminator on the rollout's pairs against the same
// number of sampled expert pairs, then clears the rollout's pairs.
func (im *imitation) update() {
	if im.err != nil || len(im.agentX) == 0 {
		im.agentX = im.agentX[:0]
		return
	}
	xs := make([][]float64, 0, 2*len(im.agentX))
	labels := make([]float64, 0, 2*len(im.agentX))
	for _, x := range im.agentX {
		xs = append(xs, x)
		labels = append(labels, 0)
	}
	for range im.agentX {
		k := im.rng.IntN(im.demos.Len())
		xs = append(xs, joint(im.demos.Observations[k], im.demos.Actions[k]))
		labels = append(labels, 1)
	}
	im.agentX = im.agentX[:0]
	grad := func(i int, y, dz []float64) float64 {
		z := y[0]
		dz[0] = sigmoid(z) - labels[i]
		return softplus(z) - labels[i]*z
	}
	for range im.cfg.DiscriminatorSteps {
		if _, err := im.disc.TrainBatchGradient(xs, grad, im.step); err != nil {
			im.err = fmt.Errorf("gail: discriminator: %w", err)
			return
		}
	}
}

// newDiscriminator returns a network from a pair to one logit; the logit is
// positive where the pair looks like the expert's.
func newDiscriminator(inputs int, hidden []int, rng *rand.Rand) (*nn.Network, error) {
	return nn.New(nn.Config{
		Inputs: inputs, Hidden: hidden, Outputs: 1,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rng,
	})
}

func joint(obs, action []float64) []float64 {
	x := make([]float64, 0, len(obs)+len(action))
	x = append(x, obs...)
	return append(x, action...)
}

// softplus is log(1 + e^z) without overflow; −log(1 − sigmoid(z)) equals it.
func softplus(z float64) float64 {
	if z > 0 {
		return z + math.Log1p(math.Exp(-z))
	}
	return math.Log1p(math.Exp(z))
}

func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1 / (1 + math.Exp(-z))
	}
	e := math.Exp(z)
	return e / (1 + e)
}
