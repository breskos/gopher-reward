package agent

import (
	"context"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-reward/metrics"
)

func TestStatsCountWhatTheAgentDid(t *testing.T) {
	clock := time.Unix(0, 0)
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, Holdout: 0.3, New: swapping(true), Seed: 1,
		Expiry: time.Minute, DefaultReward: 0})
	a.now = func() time.Time { return clock }
	feed(t, a, 400)
	// Two decisions that are never rewarded expire at the next Act.
	for range 2 {
		if _, err := a.Act([]float64{1}); err != nil {
			t.Fatal(err)
		}
	}
	clock = clock.Add(2 * time.Minute)
	if _, err := a.Act([]float64{1}); err != nil {
		t.Fatal(err)
	}
	s := a.Stats()
	if s.Decisions != 403 || s.Rewards != 400 || s.Expired != 2 || s.Pending != 1 {
		t.Fatalf("stats %+v, want 403 decisions, 400 rewards, 2 expired, 1 pending", s)
	}
	sw, err := a.Retrain(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !sw.Swapped {
		t.Fatal("the test needs a swap")
	}
	if err := a.Rollback(0); err == nil {
		t.Fatal("version 0 is not kept, the rollback must fail")
	}
	if err := a.Rollback(1); err != nil {
		t.Fatal(err)
	}
	s = a.Stats()
	if s.Accepted != 1 || s.Rejected != 0 || s.Rollbacks != 1 || s.Version != 1 {
		t.Fatalf("stats %+v, want one accepted swap, one rollback, version 1", s)
	}
	keep := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(false), Seed: 1})
	feed(t, keep, 400)
	if _, err := keep.Retrain(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got := keep.Stats(); got.Rejected != 1 || got.Accepted != 0 {
		t.Fatalf("stats %+v, want one rejected candidate", got)
	}
}

func TestStatsCountDrift(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 50, LogSize: 2000, New: swapping(false)})
	for i := range 600 {
		d, err := a.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		r := 0.0
		if (d.Action == 1) == (i < 300) {
			r = 1
		}
		if err := a.Reward(d.ID, r); err != nil {
			t.Fatal(err)
		}
	}
	if !a.Drifted() || a.Stats().Drifts == 0 {
		t.Fatalf("drifted %v, drifts %d; the rewards flipped at event 300", a.Drifted(), a.Stats().Drifts)
	}
}

func TestRegisterMetricsExportsTheStats(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), MinProbability: 0.05})
	reg := metrics.NewRegistry()
	if err := RegisterMetrics(reg, a, ""); err != nil {
		t.Fatal(err)
	}
	feed(t, a, 3)
	if _, err := a.Act([]float64{1}); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if _, err := reg.WriteTo(&b); err != nil {
		t.Fatal(err)
	}
	out := b.String()
	for _, want := range []string{
		"gopher_reward_agent_decisions_total 4\n",
		"gopher_reward_agent_rewards_total 3\n",
		"gopher_reward_agent_expired_total 0\n",
		"gopher_reward_agent_drifts_total 0\n",
		"gopher_reward_agent_swaps_accepted_total 0\n",
		"gopher_reward_agent_swaps_rejected_total 0\n",
		"gopher_reward_agent_rollbacks_total 0\n",
		"gopher_reward_agent_pending_decisions 1\n",
		"gopher_reward_agent_policy_version 0\n",
		"gopher_reward_agent_exploration_floor 0.05\n",
		"# TYPE gopher_reward_agent_decisions_total counter\n",
		"# TYPE gopher_reward_agent_pending_decisions gauge\n",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output misses %q:\n%s", want, out)
		}
	}
}

func TestRegisterMetricsRefusesBadInput(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false)})
	reg := metrics.NewRegistry()
	if err := RegisterMetrics(nil, a, ""); err == nil {
		t.Error("nil registry accepted")
	}
	if err := RegisterMetrics(reg, nil, ""); err == nil {
		t.Error("nil agent accepted")
	}
	if err := RegisterMetrics(reg, a, "9bad"); err == nil {
		t.Error("an invalid prefix accepted")
	}
	if err := RegisterMetrics(reg, a, "one"); err != nil {
		t.Fatal(err)
	}
	if err := RegisterMetrics(reg, a, "one"); err == nil {
		t.Error("a second registration under the same prefix accepted")
	}
	if err := RegisterMetrics(reg, a, "two"); err != nil {
		t.Errorf("a second agent prefix refused: %v", err)
	}
}

// TestRegisterMetricsRefusesTakenGaugeName registers the counters but finds a
// gauge name taken.
func TestRegisterMetricsRefusesTakenGaugeName(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false)})
	reg := metrics.NewRegistry()
	if _, err := reg.NewGauge("p_pending_decisions", "taken"); err != nil {
		t.Fatal(err)
	}
	if err := RegisterMetrics(reg, a, "p"); err == nil {
		t.Error("a taken gauge name accepted")
	}
}

// TestMetricsWhileTheAgentWorks writes the registry while goroutines act and
// reward; under the race detector it checks that the export reads the agent
// safely, and the final counts are exact.
func TestMetricsWhileTheAgentWorks(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), LogSize: 10_000})
	reg := metrics.NewRegistry()
	if err := RegisterMetrics(reg, a, ""); err != nil {
		t.Fatal(err)
	}
	const workers, each = 4, 200
	errs := make(chan error, workers+1)
	done := make(chan struct{})
	go func() {
		for {
			select {
			case <-done:
				errs <- nil
				return
			default:
				var b strings.Builder
				if _, err := reg.WriteTo(&b); err != nil {
					errs <- err
					return
				}
			}
		}
	}()
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs <- feedErr(a, each)
		}()
	}
	wg.Wait()
	close(done)
	for range workers + 1 {
		if err := <-errs; err != nil {
			t.Fatal(err)
		}
	}
	var b strings.Builder
	if _, err := reg.WriteTo(&b); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "gopher_reward_agent_decisions_total 800\n") || !strings.Contains(b.String(), "gopher_reward_agent_rewards_total 800\n") {
		t.Fatalf("final counts:\n%s", b.String())
	}
}
