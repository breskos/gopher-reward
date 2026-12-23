package envs

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func TestDelayedTargetRejectsBadDelay(t *testing.T) {
	if _, err := NewDelayedTarget(0); err == nil {
		t.Fatal("delay 0 accepted")
	}
}

func TestDelayedTargetSpacesAndErrors(t *testing.T) {
	d, err := NewDelayedTarget(2)
	if err != nil {
		t.Fatal(err)
	}
	if d.ObservationSpace() == nil || d.ActionSpace() == nil {
		t.Fatal("spaces missing")
	}
	if _, err := d.Reset(nil); err != env.ErrNilRand {
		t.Fatalf("nil rng: got %v, want %v", err, env.ErrNilRand)
	}
	if _, err := d.Step([]float64{0}); err != env.ErrNotReset {
		t.Fatalf("step before reset: got %v, want %v", err, env.ErrNotReset)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	if _, err := d.Reset(rng); err != nil {
		t.Fatal(err)
	}
	if _, err := d.Step([]float64{2}); err != env.ErrInvalidAction {
		t.Fatalf("action out of the box: got %v, want %v", err, env.ErrInvalidAction)
	}
}

// One episode of delay 3 shows the cue, stays blank, marks the decision state and
// pays only at the decision, −(a − cue)².
func TestDelayedTargetEpisode(t *testing.T) {
	for _, seed := range []uint64{1, 2, 3} {
		d, err := NewDelayedTarget(3)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(seed, 9))
		obs, err := d.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		cue := obs[0]
		if cue != 1 && cue != -1 {
			t.Fatalf("cue %v is not ±1", cue)
		}
		if obs[1] != 0 {
			t.Fatalf("first observation %v, want the cue with no decision flag", obs)
		}
		answer := 0.5 * cue
		// The episode has delay+1 = 4 steps; the decision is the last one.
		for step := 1; step <= 4; step++ {
			st, err := d.Step([]float64{answer})
			if err != nil {
				t.Fatalf("step %d: %v", step, err)
			}
			if step < 4 {
				if st.Reward != 0 || st.Terminated {
					t.Fatalf("step %d: reward %v terminated %v before the decision", step, st.Reward, st.Terminated)
				}
				if st.Observation[0] != 0 {
					t.Fatalf("step %d shows the cue %v after the first step", step, st.Observation[0])
				}
				if step == 3 && st.Observation[1] != 1 {
					t.Fatalf("the last blank step %v does not mark the decision state", st.Observation)
				}
				continue
			}
			if !st.Terminated {
				t.Fatal("the decision does not end the episode")
			}
			want := -(answer - cue) * (answer - cue)
			if math.Abs(st.Reward-want) > 1e-12 {
				t.Fatalf("decision reward %v, want %v", st.Reward, want)
			}
		}
		if _, err := d.Step([]float64{0}); err != env.ErrEpisodeOver {
			t.Fatalf("step after the end: got %v, want %v", err, env.ErrEpisodeOver)
		}
	}
}
