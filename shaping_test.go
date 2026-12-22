package reward_test

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/envs"
)

const (
	chainStates = 8
	gamma       = 0.9
)

// delayed is the reward of the chain: 1 for reaching the goal, 0 otherwise.
var delayed = reward.Func(func(c reward.Context) float64 {
	if c.Done && c.NextState[0] == chainStates-1 {
		return 1
	}
	return 0
})

// distance shapes the chain with the progress towards the goal.
var distance = func(s []float64) float64 { return s[0] / (chainStates - 1) }

// optimalQ computes the optimal action values of the chain exactly by value
// iteration, using the reward r for every transition. The model of the chain
// is known: action 0 moves left, action 1 right, the goal is absorbing.
func optimalQ(t *testing.T, r reward.Reward) [chainStates][2]float64 {
	t.Helper()
	next := func(s, a int) int {
		if a == 1 {
			return min(s+1, chainStates-1)
		}
		return max(s-1, 0)
	}
	var q [chainStates][2]float64
	for range 500 {
		var nq [chainStates][2]float64
		for s := range chainStates - 1 {
			for a := range 2 {
				ns := next(s, a)
				done := ns == chainStates-1
				rew := r.Score(reward.Context{
					State:     []float64{float64(s)},
					Action:    []float64{float64(a)},
					NextState: []float64{float64(ns)},
					Done:      done,
				})
				future := 0.0
				if !done {
					future = gamma * max(q[ns][0], q[ns][1])
				}
				nq[s][a] = rew + future
			}
		}
		q = nq
	}
	return q
}

// TestShapingKeepsBestPolicy checks NFR-03 exactly: potential-based shaping
// shifts the value of every state by -potential(state), so the greedy policy,
// which goes right everywhere, is the same as without shaping.
func TestShapingKeepsBestPolicy(t *testing.T) {
	shaped, err := reward.NewShaping(delayed, distance, gamma)
	if err != nil {
		t.Fatal(err)
	}
	plain := optimalQ(t, delayed)
	withShaping := optimalQ(t, shaped)

	for s := range chainStates - 1 {
		if plain[s][1] <= plain[s][0] || withShaping[s][1] <= withShaping[s][0] {
			t.Fatalf("state %d: best action is not right: plain %v, shaped %v", s, plain[s], withShaping[s])
		}
		for a := range 2 {
			want := plain[s][a] - distance([]float64{float64(s)})
			if math.Abs(withShaping[s][a]-want) > 1e-9 {
				t.Errorf("state %d action %d: shaped value %v, want %v", s, a, withShaping[s][a], want)
			}
		}
	}
}

// qlearn runs tabular Q-learning on a chain with reward r and returns the steps
// taken per episode. Ties go left, so the start is unbiased.
func qlearn(t *testing.T, r reward.Reward, episodes int, seed uint64) []int {
	t.Helper()
	c, err := envs.NewChain(chainStates, r)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 11))
	var q [chainStates][2]float64
	steps := make([]int, 0, episodes)
	const alpha, epsilon = 0.5, 0.1
	for range episodes {
		obs, err := c.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		n := 0
		for {
			s := int(obs[0])
			a := 0
			switch {
			case rng.Float64() < epsilon:
				a = rng.IntN(2)
			case q[s][1] > q[s][0]:
				a = 1
			}
			st, err := c.Step([]float64{float64(a)})
			if err != nil {
				t.Fatal(err)
			}
			n++
			ns := int(st.Observation[0])
			target := st.Reward
			if !st.Done() {
				target += gamma * max(q[ns][0], q[ns][1])
			}
			q[s][a] += alpha * (target - q[s][a])
			obs = st.Observation
			if st.Done() {
				break
			}
		}
		steps = append(steps, n)
	}
	return steps
}

// TestShapingSpeedsLearning checks that the shaped agent learns faster: in the
// same number of episodes it takes fewer steps and finds the shortest path
// earlier. Without shaping the agent rarely reaches the goal at random at all.
func TestShapingSpeedsLearning(t *testing.T) {
	shaped, err := reward.NewShaping(delayed, distance, gamma)
	if err != nil {
		t.Fatal(err)
	}
	const episodes = 300
	const seed = 3
	plainSteps := qlearn(t, delayed, episodes, seed)
	shapedSteps := qlearn(t, shaped, episodes, seed)

	sumPlain, sumShaped := 0, 0
	for i := range episodes {
		sumPlain += plainSteps[i]
		sumShaped += shapedSteps[i]
	}
	if sumShaped >= sumPlain {
		t.Errorf("shaping did not reduce the steps: shaped %d, plain %d", sumShaped, sumPlain)
	}
	fo, fp := firstOptimal(shapedSteps), firstOptimal(plainSteps)
	if fo < 0 || (fp >= 0 && fo >= fp) {
		t.Errorf("first shortest episode: shaped %d, plain %d", fo, fp)
	}
	t.Logf("first %d episodes: steps plain %d, shaped %d; first shortest episode: plain %d, shaped %d",
		episodes, sumPlain, sumShaped, fp, fo)
}

// firstOptimal returns the index of the first episode that took the shortest
// path to the goal, or -1.
func firstOptimal(steps []int) int {
	for i, n := range steps {
		if n == chainStates-1 {
			return i
		}
	}
	return -1
}
