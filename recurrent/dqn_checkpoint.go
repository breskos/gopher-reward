package recurrent

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"slices"
)

// DQNCheckpoint is the state of a TrainDQN run after an episode and its
// updates: the online and target networks, the optimizer state, the stored
// episodes of the replay, the random source and the counters. The next episode
// starts from a reset drawn from the random source, so no state of the
// environment is needed: ResumeDQN continues the run as if it had not stopped.
//
// The fields are exported so that a checkpoint can be inspected; use Write and
// ReadDQNCheckpoint to store it.
type DQNCheckpoint struct {
	Version int    `json:"version"`
	Cell    string `json:"cell"`
	// Steps and Updates count the environment steps and the updates done;
	// Returns holds the return of every episode, and Loss that of the last update.
	Steps   int       `json:"steps"`
	Updates int       `json:"updates"`
	Returns []float64 `json:"returns"`
	Loss    float64   `json:"loss"`
	// Online and Target are the parameter tensors of the two networks; Opt is
	// the state of the optimizer of the online network.
	Online [][]float64 `json:"online"`
	Target [][]float64 `json:"target"`
	Opt    AdamState   `json:"optimizer"`
	// Replay holds the stored episodes, oldest first.
	Replay []StoredEpisode `json:"replay"`
	// Rng is the state of the random source of the run.
	Rng []byte `json:"rng"`
}

// StoredEpisode is one episode of the replay of TrainDQN: Obs has one
// observation more than Actions and Rewards, the last one after the final
// step; Terminal reports that the episode ended in a terminal state. States
// holds, with DQNConfig.StoredState, the recurrent state before every step.
type StoredEpisode struct {
	Obs      [][]float64 `json:"obs"`
	Actions  []int       `json:"actions"`
	Rewards  []float64   `json:"rewards"`
	Terminal bool        `json:"terminal,omitempty"`
	States   [][]float64 `json:"states,omitempty"`
}

// Write stores the checkpoint as JSON.
func (c *DQNCheckpoint) Write(w io.Writer) error {
	c.Version = checkpointVersion
	return json.NewEncoder(w).Encode(c)
}

// ReadDQNCheckpoint reads a checkpoint written by [DQNCheckpoint.Write]. The
// tensors and the replay are checked against the configuration when the run
// resumes.
func ReadDQNCheckpoint(r io.Reader) (*DQNCheckpoint, error) {
	var c DQNCheckpoint
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("recurrent: read checkpoint: %w", err)
	}
	if c.Version != checkpointVersion {
		return nil, fmt.Errorf("recurrent: checkpoint version %d, this version reads %d", c.Version, checkpointVersion)
	}
	if c.Steps < 1 || len(c.Returns) == 0 || len(c.Replay) == 0 {
		return nil, fmt.Errorf("recurrent: checkpoint after %d steps, %d episodes and %d stored; a checkpoint follows an episode", c.Steps, len(c.Returns), len(c.Replay))
	}
	return &c, nil
}

// dqnRun is the state of a TrainDQN run that a checkpoint saves.
type dqnRun struct {
	cell           string
	online, target cell
	opt            *adam
	buffer         *[]storedEpisode
	src            *rand.PCG
	res            *DQNResult
}

func (r dqnRun) checkpoint() *DQNCheckpoint {
	c := &DQNCheckpoint{
		Version: checkpointVersion, Cell: r.cell,
		Steps: r.res.Steps, Updates: r.res.Updates, Returns: slices.Clone(r.res.Returns), Loss: r.res.Loss,
		Online: tensorsOf(r.online), Target: tensorsOf(r.target), Opt: adamOf(r.opt),
	}
	for _, ep := range *r.buffer {
		se := StoredEpisode{Obs: ep.obs, Actions: ep.actions, Rewards: ep.rewards, Terminal: ep.terminal}
		for _, st := range ep.states {
			se.States = append(se.States, st)
		}
		c.Replay = append(c.Replay, se)
	}
	// A PCG always marshals.
	c.Rng, _ = r.src.MarshalBinary()
	return c
}

func (r dqnRun) restore(c *DQNCheckpoint, cfg DQNConfig, actions int) error {
	switch {
	case c.Cell != cfg.Cell:
		return fmt.Errorf("recurrent: the checkpoint is of a %s cell, the config uses %s", c.Cell, cfg.Cell)
	case len(c.Replay) > cfg.BufferEpisodes:
		return fmt.Errorf("recurrent: the checkpoint stores %d episodes, the config keeps %d", len(c.Replay), cfg.BufferEpisodes)
	}
	if err := setShared(r.online.tensors(), c.Online); err != nil {
		return fmt.Errorf("recurrent: checkpoint online network: %w", err)
	}
	if err := setShared(r.target.tensors(), c.Target); err != nil {
		return fmt.Errorf("recurrent: checkpoint target network: %w", err)
	}
	if err := c.Opt.restore(r.opt, "online"); err != nil {
		return err
	}
	in := r.online.inputs()
	buffer := make([]storedEpisode, 0, len(c.Replay))
	for i, ep := range c.Replay {
		if len(ep.Actions) == 0 || len(ep.Rewards) != len(ep.Actions) || len(ep.Obs) != len(ep.Actions)+1 {
			return fmt.Errorf("recurrent: stored episode %d has %d observations, %d actions and %d rewards", i, len(ep.Obs), len(ep.Actions), len(ep.Rewards))
		}
		for _, o := range ep.Obs {
			if len(o) != in {
				return fmt.Errorf("recurrent: stored episode %d has an observation of size %d, the network takes %d", i, len(o), in)
			}
		}
		for _, a := range ep.Actions {
			if a < 0 || a >= actions {
				return fmt.Errorf("recurrent: stored episode %d has action %d of %d", i, a, actions)
			}
		}
		se := storedEpisode{obs: ep.Obs, actions: ep.Actions, rewards: ep.Rewards, terminal: ep.Terminal}
		if cfg.StoredState {
			if len(ep.States) != len(ep.Actions) {
				return fmt.Errorf("recurrent: stored episode %d has %d recurrent states for %d steps; StoredState needs one per step (a run without StoredState stores none)", i, len(ep.States), len(ep.Actions))
			}
			for _, st := range ep.States {
				if len(st) != r.online.stateSize() {
					return fmt.Errorf("recurrent: stored episode %d has a recurrent state of size %d, the cell has %d", i, len(st), r.online.stateSize())
				}
				se.states = append(se.states, State(st))
			}
		} else if len(ep.States) > 0 {
			return fmt.Errorf("recurrent: stored episode %d has recurrent states, but StoredState is off; resume with the config the run was started with", i)
		}
		buffer = append(buffer, se)
	}
	if err := r.src.UnmarshalBinary(c.Rng); err != nil {
		return fmt.Errorf("recurrent: checkpoint random source: %w", err)
	}
	*r.buffer = buffer
	r.res.Steps, r.res.Updates, r.res.Loss = c.Steps, c.Updates, c.Loss
	r.res.Returns = slices.Clone(c.Returns)
	return nil
}

func checkDQNCheckpoints(every int, sink func(*DQNCheckpoint) error) error {
	if every < 0 {
		return errors.New("recurrent: CheckpointEvery must not be negative; zero takes no checkpoints")
	}
	if every > 0 && sink == nil {
		return errors.New("recurrent: CheckpointEvery needs OnCheckpoint, which receives the checkpoints")
	}
	return nil
}
