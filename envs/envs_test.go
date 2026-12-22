package envs

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward"
	"github.com/breskos/gopher-reward/env"
)

// episodeRewards runs episodes of policy p on e with a fixed seed and returns
// the return and the length of every episode.
func episodeRewards(t *testing.T, e env.Env, p func([]float64) []float64, seed uint64, episodes int) (returns []float64, lengths []int) {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 7))
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			t.Fatal(err)
		}
		ret, n := 0.0, 0
		for {
			st, err := e.Step(p(obs))
			if err != nil {
				t.Fatal(err)
			}
			ret += st.Reward
			n++
			obs = st.Observation
			if st.Done() {
				break
			}
		}
		returns = append(returns, ret)
		lengths = append(lengths, n)
	}
	return returns, lengths
}

func mean(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func trace(t *testing.T, e env.Env, seed uint64, actions []float64) []env.Step {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 1))
	obs, err := e.Reset(rng)
	if err != nil {
		t.Fatal(err)
	}
	var out []env.Step
	out = append(out, env.Step{Observation: obs})
	for _, a := range actions {
		st, err := e.Step([]float64{a})
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, st)
		if st.Done() {
			break
		}
	}
	return out
}

func sameSteps(a, b []env.Step) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i].Reward != b[i].Reward || a[i].Terminated != b[i].Terminated || a[i].Truncated != b[i].Truncated {
			return false
		}
		for j := range a[i].Observation {
			if a[i].Observation[j] != b[i].Observation[j] {
				return false
			}
		}
	}
	return true
}

func TestSameSeedSameEpisodes(t *testing.T) {
	makers := map[string]func() env.Env{
		"cartpole": func() env.Env { e, _ := NewCartPole(nil); return e },
		"bandit": func() env.Env {
			e, _ := NewBandit([]float64{0.3, 0.7}, nil)
			return e
		},
		"contextual": func() env.Env {
			e, _ := NewContextualBandit([][]float64{{1, 0}, {0, 1}}, 0.5, nil)
			return e
		},
		"chain": func() env.Env { e, _ := NewChain(5, nil); return e },
	}
	actions := []float64{1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0}
	for name, mk := range makers {
		t.Run(name, func(t *testing.T) {
			a := trace(t, mk(), 42, actions)
			b := trace(t, mk(), 42, actions)
			if !sameSteps(a, b) {
				t.Fatal("the same seed gave different episodes")
			}
		})
	}
}

func TestCartPoleBestPolicyBalancesFullEpisode(t *testing.T) {
	// Pushing towards the side the pole leans to keeps it balanced: every
	// episode reaches the 500 step limit, a mean return of 500.
	e, err := NewCartPole(nil)
	if err != nil {
		t.Fatal(err)
	}
	balance := func(obs []float64) []float64 {
		if obs[2]+0.5*obs[3] > 0 {
			return []float64{1}
		}
		return []float64{0}
	}
	returns, lengths := episodeRewards(t, e, balance, 1, 100)
	if m := mean(returns); m < 475 {
		t.Fatalf("mean return of the balancing policy = %.1f, want at least 475", m)
	}
	for _, n := range lengths {
		if n != 500 {
			t.Fatalf("episode of %d steps, want 500", n)
		}
	}
}

func TestCartPoleRandomPolicyFalls(t *testing.T) {
	e, _ := NewCartPole(nil)
	rng := rand.New(rand.NewPCG(9, 9))
	random := func([]float64) []float64 { return []float64{float64(rng.IntN(2))} }
	_, lengths := episodeRewards(t, e, random, 2, 50)
	total := 0
	for _, n := range lengths {
		total += n
	}
	if mean := float64(total) / float64(len(lengths)); mean >= 100 {
		t.Fatalf("random policy lasted %.0f steps on average, expected it to fall early", mean)
	}
}

func TestCartPoleStepErrors(t *testing.T) {
	e, _ := NewCartPole(nil)
	if _, err := e.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("Step before Reset: %v", err)
	}
	if _, err := e.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("Reset(nil): %v", err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	obs, err := e.Reset(rng)
	if err != nil {
		t.Fatal(err)
	}
	if len(obs) != 4 || !e.ObservationSpace().Contains(obs) {
		t.Fatalf("first observation %v not in the observation space", obs)
	}
	if _, err := e.Step([]float64{2}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("invalid action: %v", err)
	}
	if e.ActionSpace().Dim() != 1 || e.ActionSpace().Width() != 2 {
		t.Fatalf("action space = %v", e.ActionSpace())
	}
}

func TestCartPoleEndsEpisode(t *testing.T) {
	e, _ := NewCartPole(nil)
	_, _ = e.Reset(rand.New(rand.NewPCG(3, 3)))
	// Always pushing right makes the cart leave the track or the pole fall.
	var last env.Step
	n := 0
	for {
		st, err := e.Step([]float64{1})
		if err != nil {
			t.Fatal(err)
		}
		n++
		last = st
		if st.Done() {
			break
		}
		if n > 500 {
			t.Fatal("episode did not end within the limit")
		}
	}
	if !last.Terminated {
		t.Fatalf("episode of %d steps was not terminated by falling", n)
	}
	if _, err := e.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("Step after the end: %v", err)
	}
	if _, err := e.Reset(rand.New(rand.NewPCG(3, 3))); err != nil {
		t.Fatal(err)
	}
	if _, err := e.Step([]float64{0}); err != nil {
		t.Fatal("Reset did not start a new episode:", err)
	}
}

func TestCartPoleCustomReward(t *testing.T) {
	r := reward.Func(func(c reward.Context) float64 {
		if c.Done {
			return -10
		}
		return 0.5
	})
	e, err := NewCartPole(r)
	if err != nil {
		t.Fatal(err)
	}
	returns, _ := episodeRewards(t, e, func([]float64) []float64 { return []float64{0} }, 4, 1)
	if returns[0] >= 0 {
		t.Fatalf("custom reward ignored: return %v", returns[0])
	}
}

func TestBandit(t *testing.T) {
	b, err := NewBandit([]float64{0.2, 0.8, 0.5}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if b.BestArm() != 1 {
		t.Fatalf("BestArm = %d, want 1", b.BestArm())
	}
	if b.ObservationSpace().Dim() != 1 || b.ActionSpace().Width() != 3 {
		t.Fatal("unexpected spaces")
	}
	if _, err := b.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("Step before Reset: %v", err)
	}
	if _, err := b.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("Reset(nil): %v", err)
	}
	if _, err := b.Reset(rand.New(rand.NewPCG(1, 1))); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Step([]float64{5}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("invalid arm: %v", err)
	}
	if _, err := b.Step([]float64{2}); err != nil {
		t.Fatal(err)
	}
	if _, err := b.Step([]float64{2}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("second pull in one episode: %v", err)
	}
	p := b.Probabilities()
	p[0] = 9
	if b.Probabilities()[0] != 0.2 {
		t.Fatal("Probabilities returned the internal slice")
	}
}

func TestBanditBestArmPaysMost(t *testing.T) {
	b, _ := NewBandit([]float64{0.2, 0.8, 0.5}, nil)
	best := func([]float64) []float64 { return []float64{float64(b.BestArm())} }
	returns, _ := episodeRewards(t, b, best, 5, 20000)
	if m := mean(returns); math.Abs(m-0.8) > 0.02 {
		t.Fatalf("mean reward of the best arm = %.3f, want 0.8 ± 0.02", m)
	}
}

func TestBanditCustomRewardSeesDraw(t *testing.T) {
	r := reward.Func(func(c reward.Context) float64 { return 10 * c.Outcome["draw"] })
	b, _ := NewBandit([]float64{1}, r)
	returns, _ := episodeRewards(t, b, func([]float64) []float64 { return []float64{0} }, 6, 3)
	for _, v := range returns {
		if v != 10 {
			t.Fatalf("return = %v, want 10 for a certain arm", v)
		}
	}
}

func TestDriftingBanditChangesAtStep(t *testing.T) {
	b, err := NewDriftingBandit([]float64{0.9, 0.1}, []float64{0.1, 0.9}, 5, nil)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(2, 2))
	for step := range 10 {
		want := 0
		if step >= 5 {
			want = 1
		}
		if got := b.BestArm(); got != want {
			t.Fatalf("step %d: BestArm = %d, want %d", step, got, want)
		}
		if _, err := b.Reset(rng); err != nil {
			t.Fatal(err)
		}
		if _, err := b.Step([]float64{float64(b.BestArm())}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestDriftingBanditValidation(t *testing.T) {
	if _, err := NewDriftingBandit([]float64{0.5}, []float64{0.5, 0.5}, 1, nil); err == nil {
		t.Error("arms of different length accepted")
	}
	if _, err := NewDriftingBandit([]float64{0.5}, []float64{0.5}, -1, nil); err == nil {
		t.Error("negative changeAt accepted")
	}
	if _, err := NewDriftingBandit([]float64{2}, []float64{0.5}, 1, nil); err == nil {
		t.Error("probability above 1 accepted")
	}
	if _, err := NewDriftingBandit([]float64{0.5}, []float64{-0.1}, 1, nil); err == nil {
		t.Error("probability below 0 accepted")
	}
}

func TestBanditValidation(t *testing.T) {
	if _, err := NewBandit(nil, nil); err == nil {
		t.Error("bandit without arms accepted")
	}
	if _, err := NewBandit([]float64{math.NaN()}, nil); err == nil {
		t.Error("NaN probability accepted")
	}
}

func TestContextualBanditBestActionAndQuality(t *testing.T) {
	// Action 0 pays x[0], action 1 pays x[1]: the best action depends on the
	// context.
	c, err := NewContextualBandit([][]float64{{1, 0}, {0, 1}}, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if k, err := c.BestAction([]float64{0.9, 0.1}); err != nil || k != 0 {
		t.Fatalf("BestAction = %d, %v; want 0", k, err)
	}
	if k, err := c.BestAction([]float64{-0.2, 0.7}); err != nil || k != 1 {
		t.Fatalf("BestAction = %d, %v; want 1", k, err)
	}
	if _, err := c.BestAction([]float64{2, 0}); err == nil {
		t.Fatal("BestAction accepted a context outside [-1, 1]")
	}

	// Acting with the best action earns the expected reward. Here the noise is
	// zero, so the drawn value equals the expected one.
	policy := func(obs []float64) []float64 {
		k, _ := c.BestAction(obs)
		return []float64{float64(k)}
	}
	returns, _ := episodeRewards(t, c, policy, 8, 2000)
	// The mean of max(x0, x1) over uniform contexts in [-1,1]^2 is 1/3.
	const want = 1.0 / 3.0
	if m := mean(returns); math.Abs(m-want) > 0.03 {
		t.Fatalf("mean return = %.3f, want about %.3f", m, want)
	}
}

func TestContextualBanditOutcomeAndErrors(t *testing.T) {
	c, _ := NewContextualBandit([][]float64{{1}, {-1}}, 0.1, nil)
	if _, err := c.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("Step before Reset: %v", err)
	}
	if _, err := c.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("Reset(nil): %v", err)
	}
	obs, err := c.Reset(rand.New(rand.NewPCG(5, 5)))
	if err != nil {
		t.Fatal(err)
	}
	if !c.ObservationSpace().Contains(obs) {
		t.Fatal("context outside the observation space")
	}
	if _, err := c.Step([]float64{3}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("invalid action: %v", err)
	}
	st, err := c.Step([]float64{0})
	if err != nil || !st.Terminated {
		t.Fatalf("Step = %+v, %v", st, err)
	}
	if _, err := c.Step([]float64{0}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("second step: %v", err)
	}
	if c.ActionSpace().Width() != 2 {
		t.Fatal("two actions expected")
	}
}

func TestContextualBanditValidation(t *testing.T) {
	cases := map[string][][]float64{
		"no actions":      nil,
		"no features":     {{}},
		"ragged":          {{1, 2}, {1}},
		"nan weight":      {{math.NaN()}},
		"infinite weight": {{math.Inf(1)}},
	}
	for name, w := range cases {
		if _, err := NewContextualBandit(w, 0, nil); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := NewContextualBandit([][]float64{{1}}, -1, nil); err == nil {
		t.Error("negative noise accepted")
	}
	if _, err := NewContextualBandit([][]float64{{1}}, math.NaN(), nil); err == nil {
		t.Error("NaN noise accepted")
	}
}

func TestChainBestPolicyReachesGoal(t *testing.T) {
	const n = 6
	c, err := NewChain(n, nil)
	if err != nil {
		t.Fatal(err)
	}
	if c.Goal() != n-1 || c.ObservationSpace().Width() != n {
		t.Fatalf("goal %d, width %d", c.Goal(), c.ObservationSpace().Width())
	}
	right := func([]float64) []float64 { return []float64{1} }
	returns, lengths := episodeRewards(t, c, right, 3, 5)
	for i := range returns {
		if returns[i] != 1 || lengths[i] != n-1 {
			t.Fatalf("episode %d: return %v in %d steps, want 1 in %d", i, returns[i], lengths[i], n-1)
		}
	}
}

func TestChainRewardIsDelayed(t *testing.T) {
	c, _ := NewChain(4, nil)
	steps := trace(t, c, 1, []float64{1, 1, 0, 1, 1, 1})
	for i, st := range steps[1 : len(steps)-1] {
		if st.Reward != 0 {
			t.Fatalf("step %d rewarded %v before the goal", i, st.Reward)
		}
	}
	if last := steps[len(steps)-1]; last.Reward != 1 || !last.Terminated {
		t.Fatalf("goal step = %+v", last)
	}
}

func TestChainTruncatesAndWallsHold(t *testing.T) {
	c, _ := NewChain(3, nil)
	_, _ = c.Reset(rand.New(rand.NewPCG(1, 1)))
	// Moving left at the wall stays at state 0.
	st, err := c.Step([]float64{0})
	if err != nil || st.Observation[0] != 0 || st.Done() {
		t.Fatalf("left at the wall: %+v, %v", st, err)
	}
	// Oscillating between states 0 and 1 never reaches the goal: the episode is
	// truncated after 4n = 12 steps, the wall step above was the first.
	calls := 0
	for {
		calls++
		st, err = c.Step([]float64{float64(calls % 2)})
		if err != nil {
			t.Fatal(err)
		}
		if st.Done() {
			break
		}
	}
	if !st.Truncated || st.Terminated {
		t.Fatalf("expected truncation, got %+v", st)
	}
	if calls+1 != 4*3 {
		t.Fatalf("truncated after %d steps, want 12", calls+1)
	}
}

func TestChainErrors(t *testing.T) {
	if _, err := NewChain(1, nil); err == nil {
		t.Fatal("chain of one state accepted")
	}
	c, _ := NewChain(3, nil)
	if _, err := c.Step([]float64{0}); !errors.Is(err, env.ErrNotReset) {
		t.Fatalf("Step before Reset: %v", err)
	}
	if _, err := c.Reset(nil); !errors.Is(err, env.ErrNilRand) {
		t.Fatalf("Reset(nil): %v", err)
	}
	_, _ = c.Reset(rand.New(rand.NewPCG(1, 1)))
	if _, err := c.Step([]float64{9}); !errors.Is(err, env.ErrInvalidAction) {
		t.Fatalf("invalid action: %v", err)
	}
	if _, err := c.Step([]float64{1}); err != nil {
		t.Fatal(err)
	}
	if st, err := c.Step([]float64{1}); err != nil || !st.Terminated {
		t.Fatalf("reaching the goal: %+v, %v", st, err)
	}
	if _, err := c.Step([]float64{1}); !errors.Is(err, env.ErrEpisodeOver) {
		t.Fatalf("step after goal: %v", err)
	}
	if c.ActionSpace().Width() != 2 {
		t.Fatal("two actions expected")
	}
}

func TestChainCustomReward(t *testing.T) {
	c, _ := NewChain(3, reward.Func(func(reward.Context) float64 { return -1 }))
	steps := trace(t, c, 1, []float64{1})
	if steps[1].Reward != -1 {
		t.Fatalf("custom reward ignored: %v", steps[1].Reward)
	}
}
