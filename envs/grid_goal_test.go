package envs

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

func TestGridGoalRejectsASmallGrid(t *testing.T) {
	if _, err := NewGridGoal(1); err == nil {
		t.Fatal("a grid of one cell must be refused")
	}
}

func TestGridGoalStepsAndRewards(t *testing.T) {
	g, err := NewGridGoal(3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := g.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("step before reset: %v", err)
	}
	if _, err := g.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("reset without a random source: %v", err)
	}
	obs, err := g.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if len(obs) != 4 || !g.ObservationSpace().Contains(obs) {
		t.Fatalf("observation %v is not in the observation space", obs)
	}
	if g.AchievedGoal(obs)[0] == g.DesiredGoal(obs)[0] && g.AchievedGoal(obs)[1] == g.DesiredGoal(obs)[1] {
		t.Fatal("the goal must differ from the start")
	}

	// Walk the agent onto the goal: drive it to the goal's column, then its row.
	for {
		s := g.observe()
		px, py := int(round((s[0]+1)*float64(g.n-1)/2)), int(round((s[1]+1)*float64(g.n-1)/2))
		gx, gy := g.goal[0], g.goal[1]
		if px == gx && py == gy {
			break
		}
		var a float64
		switch {
		case px < gx:
			a = 3
		case px > gx:
			a = 4
		case py < gy:
			a = 1
		default:
			a = 2
		}
		st, err := g.Step([]float64{a})
		if err != nil {
			t.Fatal(err)
		}
		if st.Reward != -1 && st.Reward != 0 {
			t.Fatalf("reward %v is neither 0 nor -1", st.Reward)
		}
	}
	st, err := g.Step([]float64{0})
	if err != nil {
		t.Fatal(err)
	}
	if st.Reward != 0 {
		t.Fatalf("on the goal the reward is %v, want 0", st.Reward)
	}
}

func TestGridGoalMovesStayOnTheGrid(t *testing.T) {
	g, _ := NewGridGoal(2)
	g.ready = true
	g.pos, g.goal = [2]int{0, 0}, [2]int{1, 1}
	for _, a := range []float64{2, 4} { // down and left from the corner
		st, err := g.Step([]float64{a})
		if err != nil {
			t.Fatal(err)
		}
		if st.Observation[0] != -1 || st.Observation[1] != -1 {
			t.Fatalf("a move off the grid must leave the agent in the corner, got %v", st.Observation)
		}
	}
}

func TestGridGoalEpisodeIsTruncated(t *testing.T) {
	g, _ := NewGridGoal(4)
	rng := rand.New(rand.NewPCG(3, 4))
	if _, err := g.Reset(rng); err != nil {
		t.Fatal(err)
	}
	var st env.Step
	var err error
	for range gridGoalSteps {
		st, err = g.Step([]float64{float64(rng.IntN(5))})
		if err != nil {
			t.Fatal(err)
		}
	}
	if !st.Truncated || !st.Done() {
		t.Fatalf("the episode must end after %d steps", gridGoalSteps)
	}
	if _, err := g.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("step after the end: %v", err)
	}
}

func TestGridGoalRejectsInvalidActions(t *testing.T) {
	g, _ := NewGridGoal(3)
	if _, err := g.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	for _, a := range []float64{-1, 5, 0.5} {
		if _, err := g.Step([]float64{a}); !errors.Is(err, env.ErrInvalidAction) {
			t.Fatalf("action %v: %v", a, err)
		}
	}
}

func TestGridGoalRelabelsByGoalCell(t *testing.T) {
	g, _ := NewGridGoal(3)
	obs := []float64{-1, 1, 0, 0}
	gain := g.WithGoal(obs, []float64{-1, 1})
	if gain[0] != -1 || gain[1] != 1 || gain[2] != -1 || gain[3] != 1 {
		t.Fatalf("WithGoal gave %v", gain)
	}
	if r := g.ComputeReward(g.AchievedGoal(gain), g.DesiredGoal(gain)); r != 0 {
		t.Fatalf("an observation whose goal is its own cell has reward %v, want 0", r)
	}
	if r := g.ComputeReward([]float64{0, 0}, []float64{1, 1}); r != -1 {
		t.Fatalf("different cells have reward %v, want -1", r)
	}
}

func round(v float64) float64 {
	if v < 0 {
		return float64(int(v - 0.5))
	}
	return float64(int(v + 0.5))
}
