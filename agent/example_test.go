package agent_test

import (
	"fmt"
	"os"

	"github.com/breskos/gopher-reward/agent"
	"github.com/breskos/gopher-reward/metrics"
)

// ExampleRegisterMetrics exports the counts of an agent in the text format of
// package metrics, the format a monitoring system scrapes. The registry writes
// the metrics sorted by name.
func ExampleRegisterMetrics() {
	a, err := agent.New(agent.Config{Actions: 2, Dim: 1, Seed: 1})
	if err != nil {
		fmt.Println(err)
		return
	}
	reg := metrics.NewRegistry()
	if err := agent.RegisterMetrics(reg, a, "shop_offers"); err != nil {
		fmt.Println(err)
		return
	}
	for i := range 3 {
		d, err := a.Act([]float64{1})
		if err != nil {
			fmt.Println(err)
			return
		}
		if i < 2 { // the third decision is still waiting for its reward
			if err := a.Reward(d.ID, 1); err != nil {
				fmt.Println(err)
				return
			}
		}
	}
	s := a.Stats()
	fmt.Printf("decisions %d, rewards %d, pending %d\n", s.Decisions, s.Rewards, s.Pending)
	if _, err := reg.WriteTo(os.Stdout); err != nil {
		fmt.Println(err)
	}
	// Output:
	// decisions 3, rewards 2, pending 1
	// # HELP shop_offers_decisions_total Actions chosen by the agent.
	// # TYPE shop_offers_decisions_total counter
	// shop_offers_decisions_total 3
	// # HELP shop_offers_drifts_total Changes in the rewards found by the drift detector.
	// # TYPE shop_offers_drifts_total counter
	// shop_offers_drifts_total 0
	// # HELP shop_offers_expired_total Decisions rewarded with the default reward after the expiry.
	// # TYPE shop_offers_expired_total counter
	// shop_offers_expired_total 0
	// # HELP shop_offers_exploration_floor Least probability any action gets (Config.MinProbability).
	// # TYPE shop_offers_exploration_floor gauge
	// shop_offers_exploration_floor 0
	// # HELP shop_offers_pending_decisions Decisions waiting for their reward.
	// # TYPE shop_offers_pending_decisions gauge
	// shop_offers_pending_decisions 1
	// # HELP shop_offers_policy_version Number of the live policy.
	// # TYPE shop_offers_policy_version gauge
	// shop_offers_policy_version 0
	// # HELP shop_offers_rewards_total Rewards recorded.
	// # TYPE shop_offers_rewards_total counter
	// shop_offers_rewards_total 2
	// # HELP shop_offers_rollbacks_total Rollbacks to an earlier policy.
	// # TYPE shop_offers_rollbacks_total counter
	// shop_offers_rollbacks_total 0
	// # HELP shop_offers_swaps_accepted_total Retrainings whose candidate replaced the live policy.
	// # TYPE shop_offers_swaps_accepted_total counter
	// shop_offers_swaps_accepted_total 0
	// # HELP shop_offers_swaps_rejected_total Retrainings whose candidate was kept out.
	// # TYPE shop_offers_swaps_rejected_total counter
	// shop_offers_swaps_rejected_total 0
}
