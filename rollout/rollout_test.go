package rollout

import (
	"math"
	"testing"
)

func near(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("%s = %v, want %v", name, got, want)
	}
}

func buffer(t *testing.T, steps ...Step) *Buffer {
	t.Helper()
	var b Buffer
	for _, s := range steps {
		if err := b.Add(s); err != nil {
			t.Fatal(err)
		}
	}
	return &b
}

// An episode that terminates after three steps: GAE by hand with gamma 0.5 and
// lambda 0.5.
func TestGAETerminatedEpisode(t *testing.T) {
	b := buffer(t,
		Step{Reward: 1, Value: 2, NextValue: 1.5},
		Step{Reward: 1, Value: 1.5, NextValue: 1},
		Step{Reward: 1, Value: 1, NextValue: 0, Done: true},
	)
	adv, err := b.GAE(0.5, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	// delta = r + gamma·V(s') − V(s): 1 + 0.75 − 2 = −0.25, 1 + 0.5 − 1.5 = 0, 1 + 0 − 1 = 0.
	// A2 = 0; A1 = 0 + 0.25·0 = 0 ... A0 = −0.25 + 0.25·0 = −0.25.
	near(t, "A[2]", adv.Advantage[2], 0)
	near(t, "A[1]", adv.Advantage[1], 0)
	near(t, "A[0]", adv.Advantage[0], -0.25)
	near(t, "R[0]", adv.Return[0], -0.25+2)
	near(t, "R[2]", adv.Return[2], 1)
}

// With lambda 1 and a terminated episode, the advantage is the Monte Carlo
// return minus the value of the state.
func TestGAELambdaOneIsMonteCarlo(t *testing.T) {
	b := buffer(t,
		Step{Reward: 1, Value: 0.3, NextValue: 0.2},
		Step{Reward: 2, Value: 0.2, NextValue: 0.1},
		Step{Reward: 4, Value: 0.1, NextValue: 0, Done: true},
	)
	gamma := 0.9
	adv, err := b.GAE(gamma, 1)
	if err != nil {
		t.Fatal(err)
	}
	ret := 4.0
	near(t, "return[2]", adv.Return[2], ret)
	ret = 2 + gamma*ret
	near(t, "return[1]", adv.Return[1], ret)
	ret = 1 + gamma*ret
	near(t, "return[0]", adv.Return[0], ret)
}

// With lambda 0 the advantage is the one-step TD error.
func TestGAELambdaZeroIsTDError(t *testing.T) {
	b := buffer(t,
		Step{Reward: 1, Value: 0.5, NextValue: 2},
		Step{Reward: -1, Value: 2, NextValue: 0, Done: true},
	)
	adv, err := b.GAE(1, 0)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "A[0]", adv.Advantage[0], 1+2-0.5)
	near(t, "A[1]", adv.Advantage[1], -1-2)
}

// A time limit cuts the episode in the second step: it bootstraps from its
// NextValue, and the first step of the same episode carries its advantage up
// to the cut. The third step starts a new episode and does not look back.
func TestGAETruncatedEpisodeBootstraps(t *testing.T) {
	b := buffer(t,
		Step{Reward: 0, Value: 1, NextValue: 1},
		Step{Reward: 0, Value: 1, NextValue: 5, Done: true}, // truncated: NextValue is kept
		Step{Reward: 0, Value: 0, NextValue: 0.5},           // a new episode
	)
	adv, err := b.GAE(1, 1)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "A[1]", adv.Advantage[1], 5-1)
	near(t, "A[0]", adv.Advantage[0], 0+1*1*(5-1))
	near(t, "A[2]", adv.Advantage[2], 0.5)
}

// A rollout that ends in the middle of an episode bootstraps from the last
// step's NextValue, not from zero.
func TestGAEUnfinishedRolloutBootstraps(t *testing.T) {
	b := buffer(t, Step{Reward: 1, Value: 0, NextValue: 10})
	adv, err := b.GAE(0.9, 0.95)
	if err != nil {
		t.Fatal(err)
	}
	near(t, "A", adv.Advantage[0], 1+0.9*10)
}

func TestGAERejectsBadParameters(t *testing.T) {
	b := buffer(t, Step{Reward: 1})
	for _, c := range [][2]float64{{-0.1, 0.5}, {1.1, 0.5}, {0.9, -1}, {0.9, 2}, {math.NaN(), 0.5}} {
		if _, err := b.GAE(c[0], c[1]); err == nil {
			t.Errorf("gamma %v lambda %v accepted", c[0], c[1])
		}
	}
}

func TestEmptyBufferGAE(t *testing.T) {
	var b Buffer
	adv, err := b.GAE(0.9, 0.9)
	if err != nil || len(adv.Advantage) != 0 || len(adv.Return) != 0 {
		t.Fatalf("GAE of an empty buffer = %+v, %v", adv, err)
	}
}

func TestAddRejectsNonFinite(t *testing.T) {
	var b Buffer
	bad := []Step{
		{Reward: math.NaN()},
		{Reward: math.Inf(1)},
		{Value: math.NaN()},
		{NextValue: math.Inf(-1)},
		{LogProb: math.NaN()},
		{Obs: []float64{1, math.NaN()}},
	}
	for i, s := range bad {
		if err := b.Add(s); err == nil {
			t.Errorf("step %d accepted", i)
		}
	}
	if b.Len() != 0 {
		t.Fatalf("%d steps stored after rejections", b.Len())
	}
}

func TestResetKeepsMemory(t *testing.T) {
	b := buffer(t, Step{Reward: 1}, Step{Reward: 2})
	b.Reset()
	if b.Len() != 0 {
		t.Fatalf("Len after Reset = %d", b.Len())
	}
	if err := b.Add(Step{Reward: 3}); err != nil || b.Steps()[0].Reward != 3 {
		t.Fatalf("buffer unusable after Reset: %v", err)
	}
}

func TestNormalize(t *testing.T) {
	adv := []float64{1, 2, 3, 4, 5}
	Normalize(adv)
	mean, sq := 0.0, 0.0
	for _, a := range adv {
		mean += a
		sq += a * a
	}
	mean /= 5
	near(t, "mean", mean, 0)
	if math.Abs(sq/5-1) > 1e-12 {
		t.Fatalf("variance = %v, want 1", sq/5)
	}
}

func TestNormalizeLeavesDegenerateInputsAlone(t *testing.T) {
	one := []float64{3}
	Normalize(one)
	if one[0] != 3 {
		t.Fatalf("single advantage changed to %v", one[0])
	}
	same := []float64{2, 2, 2}
	Normalize(same)
	for _, v := range same {
		if v != 2 {
			t.Fatalf("equal advantages changed to %v", same)
		}
	}
}
