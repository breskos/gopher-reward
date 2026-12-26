package gate

import (
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
)

// Recorder wraps an environment and records the return and the cost of every
// episode that ends. It passes every call through unchanged, so a run with the
// recorder is the run without it; it measures runs that do not record costs
// themselves, such as one without a constraint. The cost is zero for an
// environment that does not report one.
type Recorder struct {
	env.Env
	cost      env.CostReporter
	ret, sum  float64
	Returns   []float64
	Costs     []float64
	lastStepC float64
}

// Record returns a recorder around e.
func Record(e env.Env) *Recorder {
	c, _ := e.(env.CostReporter)
	return &Recorder{Env: e, cost: c}
}

// Reset starts a new episode and drops the sums of an episode that did not end.
func (r *Recorder) Reset(rng *rand.Rand) ([]float64, error) {
	r.ret, r.sum, r.lastStepC = 0, 0, 0
	return r.Env.Reset(rng)
}

// Step passes the action on and adds the reward and the cost to the episode.
func (r *Recorder) Step(action []float64) (env.Step, error) {
	st, err := r.Env.Step(action)
	if err != nil {
		return st, err
	}
	r.lastStepC = 0
	if r.cost != nil {
		r.lastStepC = r.cost.LastCost()
	}
	r.ret += st.Reward
	r.sum += r.lastStepC
	if st.Done() {
		r.Returns = append(r.Returns, r.ret)
		r.Costs = append(r.Costs, r.sum)
		r.ret, r.sum = 0, 0
	}
	return st, nil
}

// LastCost returns the cost of the last step, so a learner with a constraint
// can train through the recorder.
func (r *Recorder) LastCost() float64 { return r.lastStepC }

// LastFifth returns the mean of the last fifth of v, at least its last value;
// zero for an empty v.
func LastFifth(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	from := len(v) * 4 / 5
	if from == len(v) {
		from--
	}
	sum := 0.0
	for _, x := range v[from:] {
		sum += x
	}
	return sum / float64(len(v)-from)
}
