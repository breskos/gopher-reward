package envs

import (
	"encoding/json"
	"fmt"
)

// pendulumState is the saved state of a pendulum. The random source is not part of
// it: Reset receives it, and the checkpoint keeps it.
type pendulumState struct {
	Theta    float64 `json:"theta"`
	ThetaDot float64 `json:"theta_dot"`
	Steps    int     `json:"steps"`
	Ready    bool    `json:"ready"`
	Finished bool    `json:"finished"`
}

// Snapshot returns the state of the pendulum.
func (p *Pendulum) Snapshot() ([]byte, error) {
	return json.Marshal(pendulumState{Theta: p.theta, ThetaDot: p.thetaDot, Steps: p.steps, Ready: p.ready, Finished: p.finished})
}

// Restore sets the state of the pendulum from data written by Snapshot. It checks
// the values and changes nothing when they are not usable.
func (p *Pendulum) Restore(data []byte) error {
	var s pendulumState
	if err := json.Unmarshal(data, &s); err != nil {
		return fmt.Errorf("envs: pendulum state: %w", err)
	}
	if s.Steps < 0 {
		return fmt.Errorf("envs: pendulum state has %d steps", s.Steps)
	}
	p.theta, p.thetaDot, p.steps, p.ready, p.finished = s.Theta, s.ThetaDot, s.Steps, s.Ready, s.Finished
	return nil
}
