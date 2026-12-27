package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math/rand/v2"
	"strings"
	"testing"
	"time"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/bandit"
	"github.com/breskos/gopher-reward/transition"
)

var errFault = errors.New("injected fault")

// zeroLearner never plays the logged action 1: its probabilities are always [1, 0].
type zeroLearner struct{}

func (zeroLearner) Act([]float64) (bandit.Choice, error) { return bandit.Choice{}, nil }
func (zeroLearner) Update([]float64, int, float64) error { return nil }
func (zeroLearner) Probabilities([]float64) ([]float64, error) {
	return []float64{1, 0}, nil
}
func (zeroLearner) Actions() int { return 2 }

// failingLearner refuses every update.
type failingLearner struct{ zeroLearner }

func (failingLearner) Update([]float64, int, float64) error { return errFault }

// scripted returns the learners made by the makers in turn, then ε-greedy learners.
func scripted(makers ...func(bandit.Config) (bandit.Learner, error)) func(bandit.Config) (bandit.Learner, error) {
	n := 0
	return func(c bandit.Config) (bandit.Learner, error) {
		n++
		if n <= len(makers) {
			return makers[n-1](c)
		}
		return bandit.NewEpsilonGreedy(c, 0.1)
	}
}

func uniformMaker(c bandit.Config) (bandit.Learner, error) { return &fixed{actions: c.Actions}, nil }
func zeroMaker(bandit.Config) (bandit.Learner, error)      { return zeroLearner{}, nil }
func failMaker(bandit.Config) (bandit.Learner, error)      { return nil, errFault }
func failUpdateMaker(bandit.Config) (bandit.Learner, error) {
	return failingLearner{}, nil
}

// logged appends one event with logged action 1 and the probability 0.5.
func logged(t *testing.T, a *Agent, n int) {
	t.Helper()
	for range n {
		if err := a.log.Append(transition.Transition{
			State: []float64{1}, Action: []float64{1}, Reward: 1, NextState: []float64{1},
			Done: true, Probability: 0.5,
		}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestNewReportsBadLearnersAndLogs(t *testing.T) {
	if _, err := New(Config{Actions: 2, Dim: 1, New: failMaker}); err == nil {
		t.Error("learner that fails to build accepted")
	}
	if _, err := New(Config{Actions: 2, Dim: 1, LogSize: -1, New: swapping(false)}); err == nil {
		t.Error("negative log size accepted")
	}
}

func TestActAndRewardReportBrokenDecisions(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), Seed: 1})
	if _, err := a.Act([]float64{1, 2}); err == nil {
		t.Error("act with the wrong context size accepted")
	}
	if err := a.Reward("missing", 1); !errors.Is(err, ErrUnknownEvent) {
		t.Errorf("reward of an unknown event: %v", err)
	}

	// A waiting decision with probability zero cannot be logged; its expiry fails the next call.
	cfg := Config{Actions: 2, Dim: 1, Expiry: time.Millisecond, New: swapping(false), Seed: 1}
	b := newAgent(t, cfg)
	b.pending["old"] = pending{x: []float64{1}, action: 1, prob: 0, created: time.Now().Add(-time.Hour)}
	if _, err := b.Act([]float64{1}); err == nil {
		t.Error("act with an expired decision that cannot be logged accepted")
	}
	c := newAgent(t, cfg)
	c.pending["old"] = pending{x: []float64{1}, action: 1, prob: 0, created: time.Now().Add(-time.Hour)}
	if err := c.Reward("other", 1); err == nil {
		t.Error("reward whose expiry cannot be logged accepted")
	}
}

func TestLearnRejectsDecisionsThatCannotBeApplied(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), Seed: 1})
	// Wrong-size context: the live policy refuses the update.
	a.pending["bad"] = pending{x: []float64{1, 2}, action: 0, prob: 0.5, created: time.Now()}
	if err := a.Reward("bad", 1); err == nil {
		t.Error("update with a context of the wrong size accepted")
	}
	// Probability zero: the update is applied but the log refuses the event.
	a.pending["zero"] = pending{x: []float64{1}, action: 0, prob: 0, created: time.Now()}
	if err := a.Reward("zero", 1); err == nil {
		t.Error("event with probability zero accepted into the log")
	}
}

func TestOutcomeRejectsUnknownDecisions(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, New: swapping(false), Seed: 1, Reward: fixedReward{}}
	a := newAgent(t, cfg)
	if err := a.Outcome("nope", map[string]float64{"x": 1}); !errors.Is(err, ErrUnknownEvent) {
		t.Errorf("outcome of an unknown event: %v", err)
	}
}

func TestRetrainReportsEachStage(t *testing.T) {
	base := func(new func(bandit.Config) (bandit.Learner, error)) Config {
		return Config{Actions: 2, Dim: 1, MinEvents: 10, LogSize: 1000, Holdout: 0.5, New: new, Seed: 2}
	}

	// The context is cancelled after the events were checked.
	a := newAgent(t, base(swapping(true)))
	logged(t, a, 20)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := a.Retrain(ctx); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled retrain: %v", err)
	}

	// The candidate cannot be built.
	a = newAgent(t, base(scripted(uniformMaker, failMaker)))
	logged(t, a, 20)
	if _, err := a.Retrain(context.Background()); err == nil {
		t.Error("candidate that fails to build accepted")
	}

	// The candidate refuses the replayed events.
	a = newAgent(t, base(scripted(uniformMaker, failUpdateMaker)))
	logged(t, a, 20)
	if _, err := a.Retrain(context.Background()); err == nil {
		t.Error("candidate that refuses updates accepted")
	}

	// The live policy assigns no probability to the logged actions of the held events.
	a = newAgent(t, base(scripted(zeroMaker)))
	logged(t, a, 20)
	if _, err := a.Retrain(context.Background()); err == nil || !strings.Contains(err.Error(), "judge live") {
		t.Errorf("live policy without overlap: %v", err)
	}

	// The candidate assigns no probability to the logged actions of the held events.
	a = newAgent(t, base(scripted(uniformMaker, zeroMaker)))
	logged(t, a, 20)
	if _, err := a.Retrain(context.Background()); err == nil || !strings.Contains(err.Error(), "judge candidate") {
		t.Errorf("candidate without overlap: %v", err)
	}
}

func TestRollbackReportsBrokenLearners(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: scripted(uniformMaker), Seed: 3}
	a := newAgent(t, cfg)
	feed(t, a, 400)
	if s, err := a.Retrain(context.Background()); err != nil || !s.Swapped {
		t.Fatalf("setup swap: %+v %v", s, err)
	}
	number := a.Version()

	// The learner for the rollback cannot be built.
	cfg.New = scripted(uniformMaker, failMaker)
	b := newAgent(t, cfg)
	b.versions = append(b.versions, version{number: number, data: a.log.Snapshot()})
	if err := b.Rollback(number); err == nil {
		t.Error("rollback with a learner that fails to build accepted")
	}

	// The learner for the rollback refuses the replayed events.
	cfg.New = scripted(uniformMaker, failUpdateMaker)
	c := newAgent(t, cfg)
	c.versions = append(c.versions, version{number: number, data: a.log.Snapshot()})
	if err := c.Rollback(number); err == nil {
		t.Error("rollback with a learner that refuses updates accepted")
	}
}

func TestVersionsAreTrimmed(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, Versions: 2, New: swapping(false), Seed: 1})
	for n := 1; n <= 4; n++ {
		a.keepVersionLocked(version{number: n})
	}
	if len(a.versions) != 2 || a.versions[0].number != 3 || a.versions[1].number != 4 {
		t.Fatalf("kept versions %+v, want 3 and 4", a.versions)
	}
}

func TestWindowUsesOnlyEventsSinceTheChange(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: swapping(false), Seed: 1})
	logged(t, a, 5)
	a.drifted = true
	a.sinceDrift = 2
	if w := a.window(); len(w) != 2 {
		t.Fatalf("window after a change has %d events, want 2", len(w))
	}
	a.drifted = false
	if w := a.window(); len(w) != 5 {
		t.Fatalf("window without a change has %d events, want 5", len(w))
	}
}

func TestPolicyOfFallsBackOnAWrongContext(t *testing.T) {
	l, err := bandit.NewEpsilonGreedy(bandit.Config{Actions: 3, Dim: 1, Seed: 1}, 0.1)
	if err != nil {
		t.Fatal(err)
	}
	got := policyOf(l, 0)(make([]float64, 5))
	if len(got) != 3 || got[0] != 0 || got[2] != 0 {
		t.Fatalf("policy on a wrong context = %v, want zeros", got)
	}
}

func TestPickTakesTheLastActionWhenProbabilitiesFallShort(t *testing.T) {
	q := []float64{0.2, 0.3}
	if a := pick(q, 0.1); a != 0 {
		t.Fatalf("pick(0.1) = %d", a)
	}
	if a := pick(q, 0.9); a != 1 {
		t.Fatalf("pick(0.9) = %d, want the last action", a)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	if a := sample(rng, []float64{0, 1}); a != 1 {
		t.Fatalf("sample of a certain action = %d", a)
	}
}

func TestRunCallsBackAfterEachRetraining(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(true), Seed: 3})
	feed(t, a, 400)
	ctx, cancel := context.WithCancel(context.Background())
	calls := make(chan error, 8)
	done := make(chan struct{})
	go func() {
		a.Run(ctx, time.Millisecond, func(_ Swap, err error) { calls <- err })
		close(done)
	}()
	select {
	case err := <-calls:
		if err != nil {
			t.Fatalf("retraining failed: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("no retraining callback")
	}
	cancel()
	<-done
}

func TestSaveReportsLearnersThatCannotBeSaved(t *testing.T) {
	a := newAgent(t, Config{Actions: 2, Dim: 1, New: scripted(zeroMaker), Seed: 1})
	var buf bytes.Buffer
	if err := a.Write(&buf); err == nil {
		t.Error("saving a learner the format does not know accepted")
	}
}

// mutate saves a fresh agent, changes one field of its state and loads the result.
func mutate(t *testing.T, change func(map[string]any)) error {
	t.Helper()
	cfg := Config{Actions: 2, Dim: 1, MinEvents: 100, LogSize: 1000, New: swapping(false), Seed: 4}
	a := newAgent(t, cfg)
	feed(t, a, 30)
	if _, err := a.Act([]float64{1}); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	var st map[string]any
	if err := json.Unmarshal(buf.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	change(st)
	raw, err := json.Marshal(st)
	if err != nil {
		t.Fatal(err)
	}
	_, err = Read(bytes.NewReader(raw), cfg)
	return err
}

func TestLoadRejectsCorruptedState(t *testing.T) {
	if _, err := Read(strings.NewReader("{"), Config{Actions: 2, Dim: 1}); err == nil {
		t.Error("truncated state accepted")
	}
	if _, err := Read(strings.NewReader(`{"format":1}`), Config{}); err == nil {
		t.Error("configuration that cannot build an agent accepted")
	}
	cases := map[string]func(map[string]any){
		"live policy":   func(st map[string]any) { st["live"] = "not a policy" },
		"missing drift": func(st map[string]any) { delete(st, "adwin") },
		"logged event":  func(st map[string]any) { st["log"].([]any)[0].(map[string]any)["probability"] = 0 },
		"waiting decision": func(st map[string]any) {
			st["pending"] = map[string]any{"e9": map[string]any{"x": []float64{1, 2}, "action": 0, "prob": 0.5}}
		},
		"random source": func(st map[string]any) { st["rng"] = []byte{1, 2, 3} },
		"format number": func(st map[string]any) { st["format"] = 99 },
	}
	for name, change := range cases {
		if err := mutate(t, change); err == nil {
			t.Errorf("%s: corrupted state accepted", name)
		}
	}
}

func TestLoadRejectsAnotherActionCount(t *testing.T) {
	cfg := Config{Actions: 2, Dim: 1, New: swapping(false), Seed: 4}
	a := newAgent(t, cfg)
	var buf bytes.Buffer
	if err := a.Write(&buf); err != nil {
		t.Fatal(err)
	}
	if _, err := Read(&buf, Config{Actions: 3, Dim: 1, New: swapping(false), Seed: 4}); err == nil {
		t.Error("state of two actions loaded into three")
	}
}

// fixedReward scores an outcome by its first value.
type fixedReward struct{}

func (fixedReward) Score(c reward.Context) float64 { return 0 }
