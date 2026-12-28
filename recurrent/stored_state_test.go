package recurrent

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/space"
)

func testCells(t *testing.T) map[string]cell {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	g, err := NewGRU(2, 3, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	l, err := NewLSTM(2, 3, 2, rng)
	if err != nil {
		t.Fatal(err)
	}
	return map[string]cell{"gru": g, "lstm": l}
}

// forwardFrom a state gives the outputs of stepping from that state, and from
// nil the outputs of forward.
func TestForwardFromMatchesSteppingFromTheState(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	xs := [][]float64{{0.1, -0.3}, {0.7, 0.2}, {-0.4, 0.5}, {0.0, 0.9}}
	for name, c := range testCells(t) {
		start := make(State, c.stateSize())
		for i := range start {
			start[i] = rng.NormFloat64() * 0.5
		}
		tr, err := c.forwardFrom(start, xs)
		if err != nil {
			t.Fatal(err)
		}
		s := append(State(nil), start...)
		for k, x := range xs {
			y, next, err := c.step(s, x)
			if err != nil {
				t.Fatal(err)
			}
			s = next
			for o := range y {
				if math.Abs(y[o]-tr.Output[k][o]) > 1e-12 {
					t.Fatalf("%s: step %d output %d: stepping %g, forwardFrom %g", name, k, o, y[o], tr.Output[k][o])
				}
			}
		}
		zero, _ := c.forward(xs)
		fromNil, _ := c.forwardFrom(nil, xs)
		for k := range xs {
			for o := range zero.Output[k] {
				if zero.Output[k][o] != fromNil.Output[k][o] {
					t.Fatalf("%s: forwardFrom(nil) differs from forward", name)
				}
			}
		}
		if _, err := c.forwardFrom(make(State, c.stateSize()+1), xs); err == nil {
			t.Fatalf("%s: a start state of the wrong size was accepted", name)
		}
	}
}

// BPTT from a non-zero start state matches the numerical gradient of the
// parameters.
func TestBPTTFromAStartStateMatchesNumericalGradient(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	const T = 4
	xs := make([][]float64, T)
	targets := make([][]float64, T)
	for k := range T {
		xs[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
		targets[k] = []float64{rng.NormFloat64(), rng.NormFloat64()}
	}
	for name, c := range testCells(t) {
		start := make(State, c.stateSize())
		for i := range start {
			start[i] = rng.NormFloat64() * 0.5
		}
		loss := func() float64 {
			tr, err := c.forwardFrom(start, xs)
			if err != nil {
				t.Fatal(err)
			}
			var l float64
			for k := range xs {
				for o := range targets[k] {
					d := tr.Output[k][o] - targets[k][o]
					l += 0.5 * d * d
				}
			}
			return l
		}
		tr, err := c.forwardFrom(start, xs)
		if err != nil {
			t.Fatal(err)
		}
		dOut := make([][]float64, T)
		for k := range T {
			dOut[k] = []float64{tr.Output[k][0] - targets[k][0], tr.Output[k][1] - targets[k][1]}
		}
		grads := c.newGrads()
		if err := tr.Backward(dOut, grads); err != nil {
			t.Fatal(err)
		}
		const h = 1e-6
		gt := grads.tensors()
		for ti, p := range c.tensors() {
			for i := range *p {
				orig := (*p)[i]
				(*p)[i] = orig + h
				up := loss()
				(*p)[i] = orig - h
				down := loss()
				(*p)[i] = orig
				if want := (up - down) / (2 * h); math.Abs(want-(*gt[ti])[i]) > 1e-5 {
					t.Fatalf("%s: tensor %d value %d: BPTT %g, numerical %g", name, ti, i, (*gt[ti])[i], want)
				}
			}
		}
	}
}

// With StoredState the replay of a checkpoint holds the state before every step:
// the zero state first, then the states the acting network passed through. The
// first checkpoint comes before any update, so the network that acted is the one
// in the checkpoint.
func TestStoredStatesAreTheStatesOfActing(t *testing.T) {
	for _, kind := range []string{"gru", "lstm"} {
		cfg := smallDQN(kind)
		cfg.StoredState, cfg.Warmup = true, 10_000
		_, cps := dqnCheckpointsOf(t, cfg, 1)
		cp := cps[0]
		if len(cp.Replay) != 1 {
			t.Fatalf("%s: %d stored episodes after the first", kind, len(cp.Replay))
		}
		g, err := envs.NewGridGoal(4)
		if err != nil {
			t.Fatal(err)
		}
		actions := g.ActionSpace().(space.Discrete).N()
		c, err := newCell(kind, len(cp.Replay[0].Obs[0]), cfg.Hidden, actions, rand.New(rand.NewPCG(0, 0)))
		if err != nil {
			t.Fatal(err)
		}
		if err := setShared(c.tensors(), cp.Online); err != nil {
			t.Fatal(err)
		}
		ep := cp.Replay[0]
		if len(ep.States) != len(ep.Actions) {
			t.Fatalf("%s: %d states for %d steps", kind, len(ep.States), len(ep.Actions))
		}
		s := c.newState()
		for k := range ep.Actions {
			for i := range s {
				if ep.States[k][i] != s[i] {
					t.Fatalf("%s: stored state %d differs from the state of acting", kind, k)
				}
			}
			_, next, err := c.step(s, ep.Obs[k])
			if err != nil {
				t.Fatal(err)
			}
			s = next
		}
	}
}

// A run with StoredState resumes exactly from every checkpoint, the states are
// part of the stored replay, and a replay without them, with states of the wrong
// size, or with states under a config without StoredState is refused.
func TestStoredStateResumeAndRefusals(t *testing.T) {
	for _, kind := range []string{"gru", "lstm"} {
		cfg := smallDQN(kind)
		cfg.StoredState = true
		full, cps := dqnCheckpointsOf(t, cfg, 7)
		if len(cps) == 0 {
			t.Fatal("no checkpoints")
		}
		resumeCfg := cfg
		resumeCfg.CheckpointEvery, resumeCfg.OnCheckpoint = 0, nil
		for _, cp := range cps {
			got, err := resumeDQN(t, resumeCfg, cp)
			if err != nil {
				t.Fatal(err)
			}
			requireSameDQN(t, kind, full, got)
		}

		cp := cps[len(cps)-1]
		off := resumeCfg
		off.StoredState = false
		if _, err := resumeDQN(t, off, cp); err == nil {
			t.Fatalf("%s: states resumed under a config without StoredState", kind)
		}
		missing := *cp
		missing.Replay = append([]StoredEpisode(nil), cp.Replay...)
		missing.Replay[0].States = nil
		if _, err := resumeDQN(t, resumeCfg, &missing); err == nil {
			t.Fatalf("%s: a replay without states resumed with StoredState", kind)
		}
		wrong := *cp
		wrong.Replay = append([]StoredEpisode(nil), cp.Replay...)
		states := append([][]float64(nil), wrong.Replay[0].States...)
		states[0] = []float64{1}
		wrong.Replay[0].States = states
		if _, err := resumeDQN(t, resumeCfg, &wrong); err == nil {
			t.Fatalf("%s: a state of the wrong size resumed", kind)
		}
	}
}
