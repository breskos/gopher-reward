package eval

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/transition"
)

// DefaultMaxSteps is the step limit of an episode when Config.MaxSteps is zero.
const DefaultMaxSteps = 10000

// Policy chooses an action for an observation. It must return an action of the
// environment's action space, or Run fails with env.ErrInvalidAction. A policy
// is called from Run's goroutine only.
type Policy func(obs []float64) []float64

// Config controls a run of Run.
type Config struct {
	// Episodes is the number of episodes to run. It must be at least 1.
	Episodes int
	// Seed makes the run reproducible: the same seed, environment and policy
	// give the same episodes, bit for bit.
	Seed uint64
	// MaxSteps cuts an episode after this many steps, if the environment has not
	// ended it. Zero selects DefaultMaxSteps.
	MaxSteps int
	// Log, if not nil, receives every step with a probability of 1, since Policy
	// is deterministic.
	Log *transition.Log
}

// Summary is the result of a run.
type Summary struct {
	// Returns is the sum of rewards of every episode.
	Returns []float64
	// Lengths is the number of steps of every episode.
	Lengths []int
	// Running is the mean return after each episode.
	Running []float64
	// MeanReturn is the mean return over all episodes.
	MeanReturn float64
	// MeanLength is the mean number of steps over all episodes.
	MeanLength float64
}

// Run plays cfg.Episodes episodes of policy p on environment e. An episode ends
// when the environment reports Terminated or Truncated, or after MaxSteps steps.
// Run checks ctx before every episode and returns ctx.Err() when it is done.
func Run(ctx context.Context, e env.Env, p Policy, cfg Config) (Summary, error) {
	if p == nil {
		return Summary{}, errors.New("eval: Run needs a policy; pass a function from observation to action, for example the Policy of a training result")
	}
	return run(ctx, e, p, nil, cfg)
}

// Stateful is a policy with memory across the steps of an episode, such as a
// recurrent network: Reset clears the memory, Act chooses the action of an
// observation and remembers it.
type Stateful interface {
	Reset()
	Act(obs []float64) []float64
}

// RunStateful is Run for a policy with memory: it calls Reset before every
// episode. The recurrent learners return such a policy from their results.
func RunStateful(ctx context.Context, e env.Env, p Stateful, cfg Config) (Summary, error) {
	if p == nil {
		return Summary{}, errors.New("eval: RunStateful needs a policy; pass the Policy of a recurrent training result")
	}
	return run(ctx, e, p.Act, p.Reset, cfg)
}

func run(ctx context.Context, e env.Env, p Policy, reset func(), cfg Config) (Summary, error) {
	if e == nil {
		return Summary{}, errors.New("eval: Run needs an environment; pass the environment the policy acts in")
	}
	if cfg.Episodes < 1 {
		return Summary{}, fmt.Errorf("eval: Run needs at least one episode, got %d; set Episodes to 10 or more for a stable mean", cfg.Episodes)
	}
	if cfg.MaxSteps < 0 {
		return Summary{}, fmt.Errorf("eval: MaxSteps must not be negative, got %d", cfg.MaxSteps)
	}
	maxSteps := cfg.MaxSteps
	if maxSteps == 0 {
		maxSteps = DefaultMaxSteps
	}

	rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9e3779b97f4a7c15))
	s := Summary{
		Returns: make([]float64, 0, cfg.Episodes),
		Lengths: make([]int, 0, cfg.Episodes),
		Running: make([]float64, 0, cfg.Episodes),
	}
	sum, steps := 0.0, 0
	for range cfg.Episodes {
		if err := ctx.Err(); err != nil {
			return Summary{}, err
		}
		if reset != nil {
			reset()
		}
		ret, length, err := episode(e, p, rng, maxSteps, cfg.Log)
		if err != nil {
			return Summary{}, err
		}
		s.Returns = append(s.Returns, ret)
		s.Lengths = append(s.Lengths, length)
		sum += ret
		steps += length
		s.Running = append(s.Running, sum/float64(len(s.Returns)))
	}
	n := float64(cfg.Episodes)
	s.MeanReturn = sum / n
	s.MeanLength = float64(steps) / n
	return s, nil
}

func episode(e env.Env, p Policy, rng *rand.Rand, maxSteps int, log *transition.Log) (ret float64, length int, err error) {
	obs, err := e.Reset(rng)
	if err != nil {
		return 0, 0, fmt.Errorf("eval: reset: %w", err)
	}
	for length < maxSteps {
		action := p(obs)
		st, err := e.Step(action)
		if err != nil {
			return ret, length, fmt.Errorf("eval: step %d: %w", length, err)
		}
		length++
		ret += st.Reward
		if log != nil {
			t := transition.Transition{
				State:       obs,
				Action:      action,
				Reward:      st.Reward,
				NextState:   st.Observation,
				Done:        st.Done(),
				Probability: 1,
			}
			if err := log.Append(t); err != nil {
				return ret, length, fmt.Errorf("eval: record step %d: %w", length-1, err)
			}
		}
		obs = st.Observation
		if st.Done() {
			break
		}
	}
	return ret, length, nil
}

// Prequential is the prequential reward of a stream: every reward is scored
// before it is used for learning, so the mean of the rewards seen so far is an
// honest estimate of what the agent earns online. Prequential is not safe for
// concurrent use.
type Prequential struct {
	count int
	mean  float64
}

// Add records the reward of one step.
func (p *Prequential) Add(reward float64) {
	p.count++
	p.mean += (reward - p.mean) / float64(p.count)
}

// Count returns the number of rewards recorded.
func (p *Prequential) Count() int { return p.count }

// Mean returns the mean reward recorded so far, or zero if none.
func (p *Prequential) Mean() float64 { return p.mean }
