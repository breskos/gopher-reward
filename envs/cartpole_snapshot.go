package envs

import (
	"encoding/json"
	"fmt"
)

// cartPoleState is the saved state of a cart-pole. The random source is not part
// of it: Reset receives the source, and the checkpoint keeps the source.
type cartPoleState struct {
	State    [4]float64 `json:"state"`
	Steps    int        `json:"steps"`
	Ready    bool       `json:"ready"`
	Finished bool       `json:"finished"`
}

// Snapshot returns the state of the cart-pole.
func (c *CartPole) Snapshot() ([]byte, error) {
	return json.Marshal(cartPoleState{State: c.state, Steps: c.steps, Ready: c.ready, Finished: c.finished})
}

// Restore sets the state of the cart-pole from data written by Snapshot. It
// checks the values and changes nothing when they are not usable.
func (c *CartPole) Restore(data []byte) error {
	var s cartPoleState
	if err := json.Unmarshal(data, &s); err != nil {
		return fmt.Errorf("envs: cart-pole state: %w", err)
	}
	if s.Steps < 0 {
		return fmt.Errorf("envs: cart-pole state has %d steps", s.Steps)
	}
	c.state, c.steps, c.ready, c.finished = s.State, s.Steps, s.Ready, s.Finished
	return nil
}
