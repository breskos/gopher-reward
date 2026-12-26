package agent

import (
	"fmt"

	"github.com/breskos/gopher-reward/metrics"
)

// DefaultMetricsPrefix is the name prefix RegisterMetrics uses for an empty
// prefix.
const DefaultMetricsPrefix = "gopher_reward_agent"

// RegisterMetrics registers the counts and the state of a in reg, under names
// that start with prefix (DefaultMetricsPrefix when empty). The values are read
// from a.Stats when reg is written, so the agent keeps no second copy:
//
//	prefix_decisions_total         actions chosen
//	prefix_rewards_total           rewards recorded
//	prefix_expired_total           decisions rewarded with DefaultReward after Expiry
//	prefix_drifts_total            changes found by the drift detector
//	prefix_swaps_accepted_total    retrainings whose candidate was swapped in
//	prefix_swaps_rejected_total    retrainings whose candidate was kept out
//	prefix_rollbacks_total         rollbacks
//	prefix_pending_decisions       decisions waiting for their reward
//	prefix_policy_version          number of the live policy
//	prefix_exploration_floor       Config.MinProbability
//
// Register an agent once per registry; a second registration under the same
// prefix is refused. To use two agents in one registry, give them two prefixes.
func RegisterMetrics(reg *metrics.Registry, a *Agent, prefix string) error {
	if reg == nil || a == nil {
		return fmt.Errorf("agent: RegisterMetrics needs a registry and an agent; got registry %v and agent %v", reg != nil, a != nil)
	}
	if prefix == "" {
		prefix = DefaultMetricsPrefix
	}
	counters := []struct {
		name, help string
		fn         func(Stats) uint64
	}{
		{"decisions_total", "Actions chosen by the agent.", func(s Stats) uint64 { return s.Decisions }},
		{"rewards_total", "Rewards recorded.", func(s Stats) uint64 { return s.Rewards }},
		{"expired_total", "Decisions rewarded with the default reward after the expiry.", func(s Stats) uint64 { return s.Expired }},
		{"drifts_total", "Changes in the rewards found by the drift detector.", func(s Stats) uint64 { return s.Drifts }},
		{"swaps_accepted_total", "Retrainings whose candidate replaced the live policy.", func(s Stats) uint64 { return s.Accepted }},
		{"swaps_rejected_total", "Retrainings whose candidate was kept out.", func(s Stats) uint64 { return s.Rejected }},
		{"rollbacks_total", "Rollbacks to an earlier policy.", func(s Stats) uint64 { return s.Rollbacks }},
	}
	for _, c := range counters {
		fn := c.fn
		if err := reg.NewCounterFunc(prefix+"_"+c.name, c.help, func() float64 { return float64(fn(a.Stats())) }); err != nil {
			return fmt.Errorf("agent: metrics: %w", err)
		}
	}
	gauges := []struct {
		name, help string
		fn         func() float64
	}{
		{"pending_decisions", "Decisions waiting for their reward.", func() float64 { return float64(a.Stats().Pending) }},
		{"policy_version", "Number of the live policy.", func() float64 { return float64(a.Stats().Version) }},
		{"exploration_floor", "Least probability any action gets (Config.MinProbability).", func() float64 { return a.cfg.MinProbability }},
	}
	for _, g := range gauges {
		if err := reg.NewGaugeFunc(prefix+"_"+g.name, g.help, g.fn); err != nil {
			return fmt.Errorf("agent: metrics: %w", err)
		}
	}
	return nil
}
