package envs

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func TestDelayedCueShowsTheCueOnceAndAsksAtTheEnd(t *testing.T) {
	d, err := NewDelayedCue(3, nil)
	if err != nil {
		t.Fatal(err)
	}
	obs, err := d.Reset(rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	if obs[0] != 1 && obs[0] != -1 || obs[1] != 0 {
		t.Fatalf("first observation %v, want the cue and no decision", obs)
	}
	cue := int(obs[0]+1) / 2
	var st env.Step
	for i := range 3 {
		st, err = d.Step([]float64{0})
		if err != nil {
			t.Fatal(err)
		}
		if st.Terminated {
			t.Fatalf("terminated after %d actions, before the decision", i+1)
		}
		if st.Observation[0] != 0 {
			t.Fatalf("the cue is visible again after %d actions", i+1)
		}
	}
	if st.Observation[1] != 1 {
		t.Fatalf("the decision is not flagged before the decision step: %v", st.Observation)
	}
	st, err = d.Step([]float64{float64(cue)})
	if err != nil {
		t.Fatal(err)
	}
	if !st.Terminated || st.Reward != 1 {
		t.Fatalf("correct answer: terminated %v reward %v", st.Terminated, st.Reward)
	}
	if _, err := d.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("step after the decision: %v", err)
	}
}

func TestDelayedCueWrongAnswerScoresZero(t *testing.T) {
	d, _ := NewDelayedCue(1, nil)
	obs, _ := d.Reset(rand.New(rand.NewPCG(2, 2)))
	cue := int(obs[0]+1) / 2
	if _, err := d.Step([]float64{0}); err != nil {
		t.Fatal(err)
	}
	st, err := d.Step([]float64{float64(1 - cue)})
	if err != nil {
		t.Fatal(err)
	}
	if st.Reward != 0 {
		t.Fatalf("wrong answer rewarded %v", st.Reward)
	}
}

func TestDelayedCueRejectsBadUse(t *testing.T) {
	if _, err := NewDelayedCue(0, nil); err == nil {
		t.Fatal("delay 0 accepted")
	}
	d, _ := NewDelayedCue(2, nil)
	if _, err := d.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("step before reset: %v", err)
	}
	if _, err := d.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("reset without rng: %v", err)
	}
	if _, err := d.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step([]float64{2}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("action 2: %v", err)
	}
}
