package agent

import (
	"context"
	"errors"
	"math"
	"sync"
	"testing"
	"time"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/bandit"
)

// fixed is a learner that alternates between the actions with probability
// one half each and never learns. It stands in for a poor live policy.
type fixed struct {
	actions int
	next    int
}

func (f *fixed) Act([]float64) (bandit.Choice, error) {
	a := f.next % f.actions
	f.next++
	return bandit.Choice{Action: a, Probability: 1 / float64(f.actions)}, nil
}
func (f *fixed) Update([]float64, int, float64) error { return nil }
func (f *fixed) Probabilities([]float64) ([]float64, error) {
	p := make([]float64, f.actions)
	for i := range p {
		p[i] = 1 / float64(f.actions)
	}
	return p, nil
}
func (f *fixed) Actions() int { return f.actions }

// swapping serves the fixed learner first and an ε-greedy learner afterwards,
// so the first live policy is poor and the candidate is learned.
func swapping(first bool) func(bandit.Config) (bandit.Learner, error) {
	made := 0
	return func(c bandit.Config) (bandit.Learner, error) {
		made++
		if made == 1 && first {
			return &fixed{actions: c.Actions}, nil
		}
		return bandit.NewEpsilonGreedy(c, 0.1)
	}
}

func newAgent(t *testing.T, cfg Config) *Agent {
	t.Helper()
	a, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return a
}

// feed serves n decisions and rewards them: action 1 pays 1, action 0 pays 0.
func feed(t *testing.T, a *Agent, n int) {
	t.Helper()
	if err := feedErr(a, n); err != nil {
		t.Fatal(err)
	}
}

// feedErr is feed for goroutines, which report with an error instead of t.Fatal.
func feedErr(a *Agent, n int) error {
	for range n {
		d, err := a.Act([]float64{1})
		if err != nil {
			return err
		}
		r := 0.0
		if d.Action == 1 {
			r = 1
		}
		if err := a.Reward(d.ID, r); err != nil {
			return err
		}
	}
	return nil
}

func TestRewardLinksByEventID(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false)})
	d, err := a.Act([]float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if d.Probability <= 0 || d.Probability > 1 {
		t.Fatalf("probability %v", d.Probability)
	}
	if err := a.Reward("missing", 1); !errors.Is(err, ErrUnknownEvent) {
		t.Errorf("unknown id: %v", err)
	}
	if err := a.Reward(d.ID, math.NaN()); err == nil {
		t.Error("NaN reward accepted")
	}
	if err := a.Reward(d.ID, 1); err != nil {
		t.Fatal(err)
	}
	if err := a.Reward(d.ID, 1); !errors.Is(err, ErrUnknownEvent) {
		t.Errorf("second reward for one event: %v", err)
	}
}

func TestRetrainNeedsEvents(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 50, LogSize: 100, New: swapping(false)})
	feed(t, a, 10)
	if _, err := a.Retrain(context.Background()); !errors.Is(err, ErrNotEnough) {
		t.Fatalf("err = %v, want ErrNotEnough", err)
	}
}

// The live policy is a fixed coin flip (value 0.5). A learned candidate puts
// most of its mass on the paying action and must replace it.
func TestRetrainSwapsWhenCandidateIsBetter(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, Holdout: 0.3, New: swapping(true), Seed: 1})
	feed(t, a, 400)
	s, err := a.Retrain(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !s.Swapped || s.Version != 1 || a.Version() != 1 {
		t.Fatalf("no swap: %+v", s)
	}
	if !(s.Candidate.Low > s.Live.Value) {
		t.Fatalf("swapped although the candidate's lower bound %.3f is not above the live value %.3f", s.Candidate.Low, s.Live.Value)
	}
	if s.Candidate.Value < 0.8 {
		t.Errorf("candidate value %.3f, want close to 1", s.Candidate.Value)
	}
}

// When the live policy is already the learned one, the guardrail keeps it.
func TestRetrainKeepsBetterLive(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(false), Seed: 1})
	feed(t, a, 400)
	s, err := a.Retrain(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if s.Swapped {
		t.Fatalf("swapped a learned live policy: live %.3f, candidate low %.3f", s.Live.Value, s.Candidate.Low)
	}
	if a.Version() != 0 {
		t.Fatalf("version %d, want 0", a.Version())
	}
}

// A change in the rewards is detected and marked until the next swap.
func TestDriftIsDetected(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 50, LogSize: 2000, New: swapping(false)})
	shiftedAt := -1
	for i := range 600 {
		d, err := a.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		r := 0.2
		if i >= 300 {
			r = 0.8
		}
		if err := a.Reward(d.ID, r); err != nil {
			t.Fatal(err)
		}
		if i < 300 && a.Drifted() {
			t.Fatalf("false alarm at event %d, before the change", i)
		}
		if i >= 300 && a.Drifted() && shiftedAt < 0 {
			shiftedAt = i
		}
	}
	if shiftedAt < 0 {
		t.Fatal("the change from 0.2 to 0.8 was not detected")
	}
	if shiftedAt-300 > 150 {
		t.Errorf("detected %d events after the change, want within 150", shiftedAt-300)
	}
}

func TestRollbackRestoresVersion(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(true), Seed: 1})
	feed(t, a, 400)
	if s, err := a.Retrain(context.Background()); err != nil || !s.Swapped {
		t.Fatalf("setup swap: %+v %v", s, err)
	}
	if err := a.Rollback(0); err == nil {
		t.Error("rollback to a version that was never swapped in accepted")
	}
	if err := a.Rollback(1); err != nil {
		t.Fatal(err)
	}
	if a.Version() != 1 {
		t.Fatalf("version %d after rollback to 1", a.Version())
	}
}

func TestRunStopsWhenCancelled(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(false)})
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		a.Run(ctx, time.Millisecond, nil)
		close(done)
	}()
	time.Sleep(10 * time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not return after cancel")
	}
}

// Decisions, rewards and retraining run together; the race detector checks the locking.
func TestConcurrentUse(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 2000, New: swapping(true), Seed: 2})
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := feedErr(a, 300); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		for range 5 {
			if _, err := a.Retrain(context.Background()); err != nil && !errors.Is(err, ErrNotEnough) {
				t.Error(err)
			}
		}
	}()
	wg.Wait()
}

func TestConfigChecks(t *testing.T) {
	bad := map[string]Config{
		"no actions":    {Dim: 1},
		"no dim":        {Actions: 2},
		"epsilon high":  {Actions: 2, Dim: 1, Epsilon: 2},
		"holdout zero":  {Actions: 2, Dim: 1, Holdout: 1.5},
		"log too small": {Actions: 2, Dim: 1, LogSize: 10, MinEvents: 100},
	}
	for name, cfg := range bad {
		if _, err := New(cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestOutcomeUsesRewardFunction(t *testing.T) {
	rf := reward.Func(func(c reward.Context) float64 { return c.Outcome["clicked"] * 2 })
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), Reward: rf})
	d, err := a.Act([]float64{1})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Outcome(d.ID, map[string]float64{"clicked": 1}); err != nil {
		t.Fatal(err)
	}
	if err := a.Outcome(d.ID, map[string]float64{"clicked": 1}); !errors.Is(err, ErrUnknownEvent) {
		t.Errorf("second outcome: %v", err)
	}
	if a.log.Len() != 1 || a.log.Snapshot()[0].Reward != 2 {
		t.Fatalf("logged %+v, want one event with reward 2", a.log.Snapshot())
	}
}

func TestOutcomeNeedsRewardFunction(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false)})
	d, _ := a.Act([]float64{1})
	if err := a.Outcome(d.ID, nil); !errors.Is(err, ErrNoReward) {
		t.Fatalf("err = %v, want ErrNoReward", err)
	}
}

// A decision that waits longer than Expiry is rewarded with DefaultReward when
// the next call runs; a reward that arrives in time is kept.
func TestExpiredDecisionGetsDefaultReward(t *testing.T) {
	clock := time.Unix(0, 0)
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), Expiry: time.Minute, DefaultReward: -1})
	a.now = func() time.Time { return clock }
	old, _ := a.Act([]float64{1})
	clock = clock.Add(30 * time.Second)
	kept, _ := a.Act([]float64{1})
	clock = clock.Add(45 * time.Second) // old is 75 s old, kept is 45 s old
	if err := a.Reward(kept.ID, 1); err != nil {
		t.Fatal(err)
	}
	if err := a.Reward(old.ID, 1); !errors.Is(err, ErrUnknownEvent) {
		t.Fatalf("expired decision still rewardable: %v", err)
	}
	logged := a.log.Snapshot()
	if len(logged) != 2 || logged[0].Reward != -1 || logged[1].Reward != 1 {
		t.Fatalf("logged rewards %+v, want -1 (expired) then 1", logged)
	}
}

// greedy0 always puts all its probability on action 0.
type greedy0 struct{ actions int }

func (g *greedy0) Act([]float64) (bandit.Choice, error) {
	return bandit.Choice{Action: 0, Probability: 1}, nil
}
func (g *greedy0) Update([]float64, int, float64) error { return nil }
func (g *greedy0) Probabilities([]float64) ([]float64, error) {
	p := make([]float64, g.actions)
	p[0] = 1
	return p, nil
}
func (g *greedy0) Actions() int { return g.actions }

func TestFloored(t *testing.T) {
	q := floored([]float64{1, 0, 0}, 0.1)
	want := []float64{0.8, 0.1, 0.1}
	sum := 0.0
	for i := range q {
		sum += q[i]
		if math.Abs(q[i]-want[i]) > 1e-12 {
			t.Fatalf("floored = %v, want %v", q, want)
		}
	}
	if math.Abs(sum-1) > 1e-12 {
		t.Fatalf("sums to %v", sum)
	}
}

// With a floor of 0.1 on two actions, a deterministic learner is served with
// probabilities 0.9 and 0.1, and the minor action is drawn about one time in ten.
func TestMinProbabilityBoundsExploration(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinProbability: 0.1, LogSize: 1000, New: func(bandit.Config) (bandit.Learner, error) {
		return &greedy0{actions: 2}, nil
	}})
	const n = 4000
	minor := 0
	for range n {
		d, err := a.Act([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		switch {
		case math.Abs(d.Probability-0.9) < 1e-12 && d.Action == 0:
		case math.Abs(d.Probability-0.1) < 1e-12 && d.Action == 1:
			minor++
		default:
			t.Fatalf("decision %+v, want action 0 with 0.9 or action 1 with 0.1", d)
		}
	}
	if frac := float64(minor) / n; frac < 0.08 || frac > 0.12 {
		t.Fatalf("minor action drawn %.3f of the time, want about 0.1", frac)
	}
}

func TestMinProbabilityMustBeAFloor(t *testing.T) {
	for _, m := range []float64{-0.1, 0.6, math.NaN()} {
		if _, err := New(Config{Actions: 2, Dim: 1, MinProbability: m}); err == nil {
			t.Errorf("MinProbability %v accepted for 2 actions", m)
		}
	}
	if _, err := New(Config{Actions: 2, Dim: 1, MinProbability: 0.5}); err != nil {
		t.Errorf("the largest floor 1/2 rejected: %v", err)
	}
}
