package bandit

import (
	"encoding/json"
	"fmt"
	"github.com/breskos/gopher-reward/internal/must"
	"io"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/internal/linalg"
)

// envelope is the stored form of a learner.
type envelope struct {
	Kind    string         `json:"kind"`
	Actions int            `json:"actions"`
	Dim     int            `json:"dim"`
	Param   float64        `json:"param"`
	Models  []linalg.State `json:"models"`
	// RNG is the state of the random source, so a loaded learner makes the
	// same choices as the original would.
	RNG []byte `json:"rng"`
}

// Write writes the state of an EpsilonGreedy, LinUCB or Thompson learner as
// JSON. A learner read with Read continues exactly as the saved one.
func Write(w io.Writer, l Learner) error {
	b := baseOf(l)
	if b == nil {
		return fmt.Errorf("bandit: cannot write a learner of type %T; Write supports *EpsilonGreedy, *LinUCB and *Thompson", l)
	}
	env := envelope{Actions: b.actions, Dim: b.dim, Models: make([]linalg.State, len(b.models))}
	switch v := l.(type) {
	case *EpsilonGreedy:
		env.Kind, env.Param = "epsilon_greedy", v.epsilon
	case *LinUCB:
		env.Kind, env.Param = "linucb", v.alpha
	case *Thompson:
		env.Kind, env.Param = "thompson", v.scale
	}
	for k, m := range b.models {
		env.Models[k] = m.State()
	}
	rng, err := b.src.MarshalBinary() // a PCG source always marshals
	must.OK(err)
	env.RNG = rng
	return json.NewEncoder(w).Encode(env)
}

// Read reads a learner written by Write. It checks the shapes of the stored
// models and the parameter, and returns an error for a corrupt or unknown state.
func Read(r io.Reader) (Learner, error) {
	var env envelope
	if err := json.NewDecoder(r).Decode(&env); err != nil {
		return nil, fmt.Errorf("bandit: read: %w", err)
	}
	src := rand.NewPCG(0, 0)
	if err := src.UnmarshalBinary(env.RNG); err != nil {
		return nil, fmt.Errorf("bandit: load random source: %w", err)
	}
	cfg := Config{Actions: env.Actions, Dim: env.Dim}
	var l Learner
	var err error
	switch env.Kind {
	case "epsilon_greedy":
		l, err = NewEpsilonGreedy(cfg, env.Param)
	case "linucb":
		l, err = NewLinUCB(cfg, env.Param)
	case "thompson":
		l, err = NewThompson(cfg, env.Param)
	default:
		return nil, fmt.Errorf("bandit: read: unknown learner kind %q; the file was not written by bandit.Write", env.Kind)
	}
	if err != nil {
		return nil, fmt.Errorf("bandit: read: %w", err)
	}
	b := baseOf(l)
	if len(env.Models) != b.actions {
		return nil, fmt.Errorf("bandit: read: %d models for %d actions; the file is corrupt or was not written by bandit.Write", len(env.Models), b.actions)
	}
	for k, s := range env.Models {
		m, err := linalg.RestoreRidge(s)
		if err != nil {
			return nil, fmt.Errorf("bandit: read: model %d: %w", k, err)
		}
		if m.Dim() != b.dim {
			return nil, fmt.Errorf("bandit: read: model %d has %d features, want %d; the file is corrupt or was not written by bandit.Write", k, m.Dim(), b.dim)
		}
		b.models[k] = m
	}
	b.src = src
	b.rng = rand.New(src)
	return l, nil
}

// baseOf returns the shared state of a learner of this package, or nil.
func baseOf(l Learner) *base {
	switch v := l.(type) {
	case *EpsilonGreedy:
		return &v.base
	case *LinUCB:
		return &v.base
	case *Thompson:
		return &v.base
	}
	return nil
}
