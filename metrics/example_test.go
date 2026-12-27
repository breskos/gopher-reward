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

// ExampleRegistry_NewCounterVec counts served requests by route and status code,
// one series per combination.
func ExampleRegistry_NewCounterVec() {
	reg := metrics.NewRegistry()
	served, _ := reg.NewCounterVec("app_served_total", "Requests served.", "route", "code")
	ok, _ := served.With("/offer", "200")
	ok.Add(2)
	failed, _ := served.With("/offer", "500")
	failed.Inc()

	_, _ = reg.WriteTo(os.Stdout)
	// Output:
	// # HELP app_served_total Requests served.
	// # TYPE app_served_total counter
	// app_served_total{route="/offer",code="200"} 2
	// app_served_total{route="/offer",code="500"} 1
}

// ExampleNewTraining shows the gauges of a training loop; a learner's Progress
// callback calls Report, as in cfg.Progress = func(it pg.Iteration) {
// tm.Report(it.Index, it.Steps, it.MeanReturn) }.
func ExampleNewTraining() {
	reg := metrics.NewRegistry()
	tm, _ := metrics.NewTraining(reg, "shop_ppo")
	tm.Report(12, 12288, 187.5)

	_, _ = reg.WriteTo(os.Stdout)
	// Output:
	// # HELP shop_ppo_mean_return Mean return of the episodes of the last report.
	// # TYPE shop_ppo_mean_return gauge
	// shop_ppo_mean_return 187.5
	// # HELP shop_ppo_steps Environment steps (or gradient steps of an offline learner) so far.
	// # TYPE shop_ppo_steps gauge
	// shop_ppo_steps 12288
	// # HELP shop_ppo_updates Updates (or iterations) of the training loop so far.
	// # TYPE shop_ppo_updates gauge
	// shop_ppo_updates 12
}
