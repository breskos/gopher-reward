// Package her implements hindsight experience replay (Andrychowicz et al., 2017)
// for goal-conditioned environments (envs.GoalEnv). A sparse reward gives no
// signal when the episode's goal is never reached. HER asks what the episode did
// reach: each stored step is copied with a goal that was reached later in the
// same episode, and it is rewarded for that goal. The copies teach the same
// off-policy learner how to reach goals, whatever goal the episode asked for.
//
// There are two ways to use it. Online, Hook is the Relabel function of the
// td3 and sac learners: they call it at the end of every episode and add the
// copies to their replay buffers. Offline, the episodes are collected, relabelled
// with Relabel, and given to td3.TrainOffline as a fixed log. The dqn learner has
// no hook: its replay stores n-step windows.
package her

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// Episode is the transitions of one episode, in order. Only the last one may
// have Done set; a truncated episode ends without it.
type Episode []transition.Transition

// Collect runs the policy for the given number of episodes and records every
// step. A nil policy draws uniform random actions from the action box, which
// is the behaviour the relabelling is tested with. An episode is cut at the
// environment's own end.
func Collect(ctx context.Context, e envs.GoalEnv, policy func(obs []float64) []float64, episodes int, seed uint64) ([]Episode, error) {
	if e == nil {
		return nil, errors.New("her: Collect needs an environment; pass a goal-conditioned one such as envs.NewPointGoal()")
	}
	if episodes < 1 {
		return nil, errors.New("her: Collect needs at least one episode")
	}
	rng := rand.New(rand.NewPCG(seed, 1))
	box, ok := e.ActionSpace().(space.Box)
	if !ok && policy == nil {
		return nil, errors.New("her: a nil policy needs a Box action space")
	}
	out := make([]Episode, 0, episodes)
	for range episodes {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		obs, err := e.Reset(rng)
		if err != nil {
			return nil, fmt.Errorf("her: reset: %w", err)
		}
		var ep Episode
		for {
			var a []float64
			if policy != nil {
				a = policy(obs)
			} else {
				a = box.Sample(rng)
			}
			st, err := e.Step(a)
			if err != nil {
				return nil, fmt.Errorf("her: step: %w", err)
			}
			ep = append(ep, transition.Transition{
				State:       append([]float64(nil), obs...),
				Action:      append([]float64(nil), a...),
				Reward:      st.Reward,
				NextState:   append([]float64(nil), st.Observation...),
				Done:        st.Terminated,
				Probability: 1,
			})
			if st.Done() {
				break
			}
			obs = st.Observation
		}
		out = append(out, ep)
	}
	return out, nil
}

// Relabel returns the transitions of the episodes together with k copies of
// each step with the future strategy: the copy asks for a goal that the episode
// reached at a later step, chosen uniformly, and its reward is recomputed for
// that goal. The last step of an episode has no later goal and gets no copy.
// With k = 0 it returns the original transitions only.
func Relabel(episodes []Episode, e envs.GoalEnv, k int, seed uint64) ([]transition.Transition, error) {
	if e == nil {
		return nil, errors.New("her: Relabel needs an environment; pass the same goal-conditioned one that collected the episodes")
	}
	if k < 0 {
		return nil, errors.New("her: k must not be negative; k is the number of goal copies per step, 4 is the usual choice")
	}
	rng := rand.New(rand.NewPCG(seed, 2))
	var out []transition.Transition
	for _, ep := range episodes {
		out = appendRelabelled(out, ep, e, k, rng, true)
	}
	return out, nil
}

// Hook returns the relabelling for the online learners: set it as the Relabel
// field of td3.Config. At the end of every episode it returns only the k
// future-goal copies of each step, as Relabel makes them, drawing the goals from
// its own seeded stream; the learner already has the episode's own transitions.
// Call it with the environment the learner trains on.
func Hook(e envs.GoalEnv, k int, seed uint64) (func(episode []transition.Transition) []transition.Transition, error) {
	if e == nil {
		return nil, errors.New("her: Hook needs an environment; pass the goal-conditioned one the learner trains on")
	}
	if k < 0 {
		return nil, errors.New("her: k must not be negative; k is the number of goal copies per step, 4 is the usual choice")
	}
	rng := rand.New(rand.NewPCG(seed, 4))
	return func(episode []transition.Transition) []transition.Transition {
		return appendRelabelled(nil, episode, e, k, rng, false)
	}, nil
}

// appendRelabelled appends one episode to out, and its k future-goal copies per
// step. The episode's own transitions are appended only with keepOriginals.
func appendRelabelled(out []transition.Transition, ep Episode, e envs.GoalEnv, k int, rng *rand.Rand, keepOriginals bool) []transition.Transition {
	for t, tr := range ep {
		if keepOriginals {
			out = append(out, tr)
		}
		if t+1 >= len(ep) {
			continue
		}
		for range k {
			f := t + 1 + rng.IntN(len(ep)-t-1)
			goal := e.AchievedGoal(ep[f].NextState)
			r := e.ComputeReward(e.AchievedGoal(tr.NextState), goal)
			out = append(out, transition.Transition{
				State:       e.WithGoal(tr.State, goal),
				Action:      tr.Action,
				Reward:      r,
				NextState:   e.WithGoal(tr.NextState, goal),
				Done:        tr.Done,
				Probability: tr.Probability,
			})
		}
	}
	return out
}

// Success runs the policy deterministically for the given number of episodes
// and returns the fraction that end with the desired goal reached: the reward
// of the last step is 0.
func Success(ctx context.Context, e envs.GoalEnv, policy func(obs []float64) []float64, episodes int, seed uint64) (float64, error) {
	if e == nil || policy == nil {
		return 0, errors.New("her: Success needs an environment and a policy; pass a goal-conditioned environment and, for example, td3.Deterministic(res)")
	}
	if episodes < 1 {
		return 0, errors.New("her: Success needs at least one episode")
	}
	rng := rand.New(rand.NewPCG(seed, 3))
	wins := 0
	for range episodes {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		obs, err := e.Reset(rng)
		if err != nil {
			return 0, fmt.Errorf("her: reset: %w", err)
		}
		last := 0.0
		for {
			st, err := e.Step(policy(obs))
			if err != nil {
				return 0, fmt.Errorf("her: step: %w", err)
			}
			last = st.Reward
			if st.Done() {
				break
			}
			obs = st.Observation
		}
		if last == 0 {
			wins++
		}
	}
	return float64(wins) / float64(episodes), nil
}
