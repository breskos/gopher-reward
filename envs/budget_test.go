package envs_test

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// A step allocates the observation it returns and nothing else. The budget is
// that one slice, with one more for the step's record.
func TestStepAllocationBudget(t *testing.T) {
	cases := map[string]func() (env.Env, []float64, error){
		"cart-pole": func() (env.Env, []float64, error) {
			e, err := envs.NewCartPole(nil)
			return e, []float64{1}, err
		},
		"pendulum": func() (env.Env, []float64, error) {
			e, err := envs.NewPendulum(nil)
			return e, []float64{0.5}, err
		},
		"mountain car": func() (env.Env, []float64, error) {
			e, err := envs.NewMountainCar(nil)
			return e, []float64{1}, err
		},
	}
	for name, mk := range cases {
		e, action, err := mk()
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, 2))
		if _, err := e.Reset(rng); err != nil {
			t.Fatal(err)
		}
		allocs := testing.AllocsPerRun(200, func() {
			st, err := e.Step(action)
			if err != nil {
				t.Fatal(err)
			}
			if st.Done() {
				if _, err := e.Reset(rng); err != nil {
					t.Fatal(err)
				}
			}
		})
		if allocs > 2 {
			t.Errorf("%s step allocates %v times, budget 2", name, allocs)
		}
	}
}
