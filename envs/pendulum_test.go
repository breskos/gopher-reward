package envs

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	reward "github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
)

func TestPendulumRewardAtKnownStates(t *testing.T) {
	// Upright, still, no torque: the best possible reward, zero.
	up := pendulumReward(rewardCtx([]float64{1, 0, 0}, []float64{0}))
	if math.Abs(up) > 1e-12 {
		t.Errorf("upright reward %v, want 0", up)
	}
	// Hanging still: the cost is θ² = π².
	down := pendulumReward(rewardCtx([]float64{-1, 0, 0}, []float64{0}))
	if math.Abs(down+math.Pi*math.Pi) > 1e-9 {
		t.Errorf("hanging reward %v, want -π²", down)
	}
	// Speed and torque cost too, and a torque beyond the limit is clipped.
	mixed := pendulumReward(rewardCtx([]float64{1, 0, 2}, []float64{5}))
	want := -(0.1*4 + 0.001*pendMaxTorque*pendMaxTorque)
	if math.Abs(mixed-want) > 1e-12 {
		t.Errorf("reward %v, want %v", mixed, want)
	}
}

func rewardCtx(state, action []float64) reward.Context {
	return reward.Context{State: state, Action: action}
}

func TestNormalizeAngleRange(t *testing.T) {
	for _, x := range []float64{-7, -math.Pi, 0, math.Pi, 3 * math.Pi} {
		y := normalizeAngle(x)
		if y < -math.Pi || y >= math.Pi {
			t.Errorf("normalizeAngle(%v) = %v outside [−π, π)", x, y)
		}
		if math.Abs(math.Cos(x)-math.Cos(y)) > 1e-9 || math.Abs(math.Sin(x)-math.Sin(y)) > 1e-9 {
			t.Errorf("normalizeAngle(%v) = %v changes the angle", x, y)
		}
	}
}

func TestPendulumEpisodeAndSpaces(t *testing.T) {
	p, err := NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	obs, err := p.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if !p.ObservationSpace().Contains(obs) {
		t.Fatalf("reset observation %v outside the space", obs)
	}
	if n := math.Hypot(obs[0], obs[1]); math.Abs(n-1) > 1e-12 {
		t.Fatalf("cos and sin are not on the circle: %v", obs)
	}
	steps := 0
	for {
		st, err := p.Step([]float64{0.5})
		if err != nil {
			t.Fatal(err)
		}
		steps++
		if st.Reward > 0 {
			t.Fatalf("positive reward %v", st.Reward)
		}
		if st.Terminated {
			t.Fatal("pendulum terminated; it only truncates")
		}
		if st.Truncated {
			break
		}
		if steps > pendMaxSteps {
			t.Fatal("no truncation after the time limit")
		}
	}
	if steps != pendMaxSteps {
		t.Fatalf("episode lasted %d steps, want %d", steps, pendMaxSteps)
	}
	if _, err := p.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Errorf("step after the end: %v", err)
	}
}

func TestPendulumRejectsBadCalls(t *testing.T) {
	p, _ := NewPendulum(nil)
	if _, err := p.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Errorf("step before reset: %v", err)
	}
	if _, err := p.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Errorf("reset without rng: %v", err)
	}
	_, _ = p.Reset(rand.New(rand.NewPCG(3, 4)))
	if _, err := p.Step([]float64{pendMaxTorque + 1}); !errors.Is(err, env.ErrInvalidAction) {
		t.Errorf("torque beyond the box: %v", err)
	}
}
