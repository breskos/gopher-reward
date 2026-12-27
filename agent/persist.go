package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"time"

	"github.com/breskos/gopher-learn/drift"
	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/transition"
)

// stateFormat is the version of the stored agent state.
const stateFormat = 1

type savedPending struct {
	X       []float64 `json:"x"`
	Action  int       `json:"action"`
	Prob    float64   `json:"prob"`
	Created time.Time `json:"created"`
}

type savedVersion struct {
	Number int                     `json:"number"`
	Data   []transition.Transition `json:"data"`
}

// state is the stored form of an agent. The configuration is not stored: a
// loaded agent takes the configuration it is loaded with, which must match.
type state struct {
	Format     int                     `json:"format"`
	Number     int                     `json:"number"`
	Live       json.RawMessage         `json:"live"`
	Log        []transition.Transition `json:"log"`
	Versions   []savedVersion          `json:"versions"`
	Pending    map[string]savedPending `json:"pending"`
	NextID     uint64                  `json:"next_id"`
	ADWIN      *drift.ADWIN            `json:"adwin"`
	SinceDrift int                     `json:"since_drift"`
	Drifted    bool                    `json:"drifted"`
	Rng        []byte                  `json:"rng"`
	// Stats holds the counts of Agent.Stats; a state written before v0.39 has
	// none, and its agent starts counting at zero.
	Stats *savedStats `json:"stats,omitempty"`
}

type savedStats struct {
	Decisions uint64 `json:"decisions"`
	Rewards   uint64 `json:"rewards"`
	Expired   uint64 `json:"expired"`
	Drifts    uint64 `json:"drifts"`
	Accepted  uint64 `json:"accepted"`
	Rejected  uint64 `json:"rejected"`
	Rollbacks uint64 `json:"rollbacks"`
}

// Write writes the state of the agent: the live policy, the logged events, the
// kept versions, the decisions waiting for a reward, the drift detector and the
// counts of Stats.
// A loaded agent continues where this one stopped.
func (a *Agent) Write(w io.Writer) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	var live bytes.Buffer
	if err := bandit.Write(&live, a.live); err != nil {
		return fmt.Errorf("agent: save live policy: %w", err)
	}
	st := state{
		Format:     stateFormat,
		Number:     a.number,
		Live:       live.Bytes(),
		Log:        a.log.Snapshot(),
		Pending:    make(map[string]savedPending, len(a.pending)),
		NextID:     a.nextID,
		ADWIN:      a.adwin,
		SinceDrift: a.sinceDrift,
		Drifted:    a.drifted,
		Stats: &savedStats{
			Decisions: a.stats.Decisions, Rewards: a.stats.Rewards, Expired: a.stats.Expired, Drifts: a.stats.Drifts,
			Accepted: a.stats.Accepted, Rejected: a.stats.Rejected, Rollbacks: a.stats.Rollbacks,
		},
	}
	rng, err := a.src.MarshalBinary()
	if err != nil {
		return fmt.Errorf("agent: save random source: %w", err)
	}
	st.Rng = rng
	for _, v := range a.versions {
		st.Versions = append(st.Versions, savedVersion{Number: v.number, Data: v.data})
	}
	for id, p := range a.pending {
		st.Pending[id] = savedPending{X: p.x, Action: p.action, Prob: p.prob, Created: p.created}
	}
	return json.NewEncoder(w).Encode(st)
}

// Read returns the agent written by Write, with the configuration cfg. The
// configuration must describe the same problem (Actions and Dim) as the saved
// agent. Rewards and decisions made before the save keep their IDs.
func Read(r io.Reader, cfg Config) (*Agent, error) {
	var st state
	if err := json.NewDecoder(r).Decode(&st); err != nil {
		return nil, fmt.Errorf("agent: read: %w", err)
	}
	if st.Format != stateFormat {
		return nil, fmt.Errorf("agent: read: format %d, want %d; the state was saved by another version, save it again with this version", st.Format, stateFormat)
	}
	a, err := New(cfg)
	if err != nil {
		return nil, err
	}
	live, err := bandit.Read(bytes.NewReader(st.Live))
	if err != nil {
		return nil, fmt.Errorf("agent: load live policy: %w", err)
	}
	if live.Actions() != a.cfg.Actions {
		return nil, fmt.Errorf("agent: read: saved policy has %d actions, config has %d; load with the config the agent was saved with", live.Actions(), a.cfg.Actions)
	}
	if st.ADWIN == nil {
		return nil, errors.New("agent: read: missing drift detector state; the file is incomplete or not an agent state written by Write")
	}
	for _, t := range st.Log {
		if len(t.State) != a.cfg.Dim || len(t.Action) != 1 {
			return nil, fmt.Errorf("agent: read: logged event does not match Dim %d; load with the config the agent was saved with", a.cfg.Dim)
		}
		if err := a.log.Append(t); err != nil {
			return nil, fmt.Errorf("agent: load log: %w", err)
		}
	}
	a.live = live
	a.number = st.Number
	for _, v := range st.Versions {
		a.versions = append(a.versions, version{number: v.Number, data: v.Data})
	}
	for id, p := range st.Pending {
		if len(p.X) != a.cfg.Dim || p.Action < 0 || p.Action >= a.cfg.Actions {
			return nil, fmt.Errorf("agent: read: waiting decision %s does not match the config; load with the config the agent was saved with", id)
		}
		a.pending[id] = pending{x: p.X, action: p.Action, prob: p.Prob, created: p.Created}
	}
	src := rand.NewPCG(0, 0)
	if err := src.UnmarshalBinary(st.Rng); err != nil {
		return nil, fmt.Errorf("agent: load random source: %w", err)
	}
	a.src = src
	a.rng = rand.New(src)
	a.nextID = st.NextID
	a.adwin = st.ADWIN
	a.sinceDrift = st.SinceDrift
	a.drifted = st.Drifted
	if s := st.Stats; s != nil {
		a.stats = Stats{
			Decisions: s.Decisions, Rewards: s.Rewards, Expired: s.Expired, Drifts: s.Drifts,
			Accepted: s.Accepted, Rejected: s.Rejected, Rollbacks: s.Rollbacks,
		}
	}
	return a, nil
}
