package td3

import (
	"bytes"
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// constantLog returns terminal transitions in random states whose logged action
// is always 0.5 and whose reward is zero, so the Bellman target of every logged
// pair is zero.
func constantLog(n int) []transition.Transition {
	rng := rand.New(rand.NewPCG(3, 3))
	out := make([]transition.Transition, n)
	for i := range out {
		s := []float64{rng.Float64()*2 - 1, rng.Float64()*2 - 1, rng.Float64()*2 - 1}
		out[i] = transition.Transition{State: s, Action: []float64{0.5}, NextState: s, Done: true, Probability: 1}
	}
	return out
}

// gap returns the mean, over the states of data, of the first critic's value at
// the logged action minus its mean value over a grid of actions in the box, and
// the mean value at the logged action.
func gap(u *updater, data []transition.Transition) (float64, float64) {
	sum, logged := 0.0, 0.0
	for _, t := range data {
		q, _ := u.critics[0].Predict(concat(t.State, t.Action))
		grid := 0.0
		for k := range 9 {
			a := -2 + 0.5*float64(k)
			g, _ := u.critics[0].Predict(concat(t.State, []float64{a}))
			grid += g[0]
		}
		sum += q[0] - grid/9
		logged += q[0]
	}
	return sum / float64(len(data)), logged / float64(len(data))
}

// TestConservativePenaltyRaisesLoggedActions checks the effect of the penalty:
// with it, the critic values the logged action well above the other actions of
// the box; without it the targets are all zero and only a small gap appears.
func TestConservativePenaltyRaisesLoggedActions(t *testing.T) {
	data := constantLog(64)
	box, err := space.NewBox([]float64{-2}, []float64{2})
	if err != nil {
		t.Fatal(err)
	}
	gaps, logged := map[float64]float64{}, map[float64]float64{}
	for _, w := range []float64{0, 1} {
		cfg, err := Config{TotalSteps: 1, Hidden: []int{16}, BatchSize: 32, ConservativeWeight: w, ConservativeSamples: 4, Seed: 1}.withDefaults()
		if err != nil {
			t.Fatal(err)
		}
		u, err := newUpdater(cfg, box, 3, rand.New(rand.NewPCG(1, 22)), rand.New(rand.NewPCG(1, 33)))
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, 44))
		for range 300 {
			batch := make([]transition.Transition, cfg.BatchSize)
			for k := range batch {
				batch[k] = data[rng.IntN(len(data))]
			}
			if err := u.update(batch); err != nil {
				t.Fatal(err)
			}
		}
		gaps[w], logged[w] = gap(u, data)
	}
	t.Logf("value of the logged action above the box mean: %.3f without the penalty, %.3f with it", gaps[0], gaps[1])
	t.Logf("value of the logged action, whose target is 0: %.3f without the penalty, %.3f with it", logged[0], logged[1])
	// Measured: 0.56 without the penalty, 2.45 with it; the logged value stays
	// at its target of zero, since the policy's samples sit at the logged action,
	// and the other actions are pushed below it. Turning either part of the
	// penalty around or off leaves a gap of at most 1.3.
	if !(gaps[1] > gaps[0]+1) {
		t.Errorf("gap %.3f with the penalty and %.3f without; the penalty should raise the logged action above the others by more than 1", gaps[1], gaps[0])
	}
}

// TestTrainOfflineConservativeRuns covers TrainOffline with both offline terms
// in short mode; the learning itself is checked by the pendulum test.
func TestTrainOfflineConservativeRuns(t *testing.T) {
	box, _ := space.NewBox([]float64{-2}, []float64{2})
	res, err := TrainOffline(context.Background(), constantLog(40), box,
		Config{TotalSteps: 30, Hidden: []int{8}, BatchSize: 8, ConservativeWeight: 1, BehaviourWeight: 2.5, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	if res.Updates != 30 || res.Steps != 0 {
		t.Fatalf("updates %d, steps %d; want 30 updates and no environment steps", res.Updates, res.Steps)
	}
	a := Deterministic(res)([]float64{0.1, 0.2, 0.3})
	if len(a) != 1 || a[0] < -2 || a[0] > 2 {
		t.Fatalf("action %v outside the box", a)
	}
}

// TestTD3CheckpointRefusesNetworksOfOtherShape replaces each stored network
// with one of the wrong size.
func TestTD3CheckpointRefusesNetworksOfOtherShape(t *testing.T) {
	_, cps := trainTD3(t, smallTD3(8))
	wrong, err := nn.New(nn.Config{Inputs: 2, Hidden: []int{4}, Outputs: 3, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	b := netBytes(wrong)
	for name, mutate := range map[string]func(*Checkpoint){
		"policy":        func(c *Checkpoint) { c.Actor = b },
		"target policy": func(c *Checkpoint) { c.TargetActor = b },
		"critic":        func(c *Checkpoint) { c.Critics[0] = b },
		"target critic": func(c *Checkpoint) { c.TargetCritics[1] = b },
	} {
		c := roundTripTD3(t, cps[0])
		mutate(c)
		var buf bytes.Buffer
		if err := c.Write(&buf); err != nil {
			t.Fatal(err)
		}
		back, err := ReadCheckpoint(&buf)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if _, err := Resume(context.Background(), tdPendulum(t), smallTD3(8), back); err == nil {
			t.Errorf("%s of the wrong shape: the run resumed", name)
		}
	}
}
