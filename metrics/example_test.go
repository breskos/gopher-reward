package metrics_test

import (
	"fmt"
	"os"

	"github.com/breskos/gopher-reward/metrics"
)

// ExampleRegistry_WriteTo writes a counter, a gauge and a histogram in the text
// exposition format.
func ExampleRegistry_WriteTo() {
	reg := metrics.NewRegistry()
	decisions, _ := reg.NewCounter("gopher_reward_decisions_total", "Decisions taken.")
	floor, _ := reg.NewGauge("gopher_reward_exploration_floor", "Current exploration floor.")
	rewards, _ := reg.NewHistogram("gopher_reward_reward", "Rewards received.", []float64{0, 0.5, 1})

	decisions.Inc()
	floor.Set(0.05)
	rewards.Observe(1)

	_, _ = reg.WriteTo(os.Stdout)
	fmt.Println("done")
	// Output:
	// # HELP gopher_reward_decisions_total Decisions taken.
	// # TYPE gopher_reward_decisions_total counter
	// gopher_reward_decisions_total 1
	// # HELP gopher_reward_exploration_floor Current exploration floor.
	// # TYPE gopher_reward_exploration_floor gauge
	// gopher_reward_exploration_floor 0.05
	// # HELP gopher_reward_reward Rewards received.
	// # TYPE gopher_reward_reward histogram
	// gopher_reward_reward_bucket{le="0"} 0
	// gopher_reward_reward_bucket{le="0.5"} 0
	// gopher_reward_reward_bucket{le="1"} 1
	// gopher_reward_reward_bucket{le="+Inf"} 1
	// gopher_reward_reward_sum 1
	// gopher_reward_reward_count 1
	// done
}
