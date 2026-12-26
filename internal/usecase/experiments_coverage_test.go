package usecase

import (
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

// The experiments report invalid arguments instead of running with them.
func TestExperimentsRejectInvalidArguments(t *testing.T) {
	if _, err := RunHVAC(1, 0, 1); err == nil {
		t.Error("HVAC without training steps accepted")
	}
	if _, err := RunHVAC(1, 100, 0); err == nil {
		t.Error("HVAC without episodes accepted")
	}
	if _, err := RunInventory(1, 0, 1); err == nil {
		t.Error("inventory without training steps accepted")
	}
	if _, err := RunInventory(1, 100, 0); err == nil {
		t.Error("inventory without episodes accepted")
	}
	if _, err := RunMaintenance(1, 0, 1); err == nil {
		t.Error("maintenance without training steps accepted")
	}
	if _, err := RunMaintenance(1, 100, 0); err == nil {
		t.Error("maintenance without episodes accepted")
	}
	if _, err := RunPricing(1, 0); err == nil {
		t.Error("pricing without rounds accepted")
	}
	if _, err := RunPricingAlpha(1, 0, 0.1); err == nil {
		t.Error("pricing with alpha and no rounds accepted")
	}
	if _, err := RunPricingTuned(1, 0, 0.1, 1); err == nil {
		t.Error("tuned pricing without rounds accepted")
	}
	if _, err := (Pricing{}).EvaluatePricing(nil, 1); err == nil {
		t.Error("pricing evaluation without data accepted")
	}
	if _, err := EvaluateChurn(nil, 1); err == nil {
		t.Error("churn evaluation without data accepted")
	}
}

var errFault = errors.New("injected fault")

// budgetEnv serves a fixed number of resets, then fails every reset after that.
type budgetEnv struct {
	env.Env
	left *int
}

func (b budgetEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if *b.left <= 0 {
		return nil, errFault
	}
	*b.left--
	return b.Env.Reset(rng)
}

// stepFault fails every step.
type stepFault struct{ env.Env }

func (stepFault) Step([]float64) (env.Step, error) { return env.Step{}, errFault }

// failingBudgets runs an experiment once with a large reset budget to count its
// resets, then checks that budgets at the start of each evaluation phase and at
// the end of the run each fail with the injected fault.
func failingBudgets(t *testing.T, episodes int, run func(left *int) error) {
	t.Helper()
	const big = 1 << 30 // fits an int on 32-bit platforms too
	left := big
	if err := run(&left); err != nil {
		t.Fatalf("run without faults: %v", err)
	}
	total := big - left
	var budgets []int
	for k := 0; k <= 10; k++ {
		budgets = append(budgets, k*episodes)
	}
	budgets = append(budgets, total-episodes, total-2*episodes)
	for _, b := range budgets {
		if b < 0 || b >= total {
			continue
		}
		left := b
		err := run(&left)
		if err == nil {
			t.Errorf("budget %d of %d resets succeeded", b, total)
		} else if !errors.Is(err, errFault) {
			t.Errorf("budget %d: unexpected error %v", b, err)
		}
	}
}

func TestEvaluationReportsEachFailedPhase(t *testing.T) {
	const episodes = 2
	failingBudgets(t, episodes, func(left *int) error {
		trainEnv, err := hvacEnv()
		if err != nil {
			t.Fatal(err)
		}
		inner, err := hvacEnv()
		if err != nil {
			t.Fatal(err)
		}
		_, err = runHVAC(trainEnv, budgetEnv{Env: inner, left: left}, 1, 200, episodes)
		return err
	})

	failingBudgets(t, episodes, func(left *int) error {
		in := DefaultInventory()
		mk := func() (env.Env, error) { return NewInventoryEnv(in) }
		evalMk := func() (env.Env, error) {
			e, err := NewInventoryEnv(in)
			if err != nil {
				return nil, err
			}
			return budgetEnv{Env: e, left: left}, nil
		}
		_, err := runInventory(in, mk, evalMk, 1, 300, episodes)
		return err
	})

	failingBudgets(t, episodes, func(left *int) error {
		m := DefaultMaintenance()
		mk := func() (env.Env, error) { return NewMaintenanceEnv(m) }
		evalMk := func() (env.Env, error) {
			e, err := NewMaintenanceEnv(m)
			if err != nil {
				return nil, err
			}
			return budgetEnv{Env: e, left: left}, nil
		}
		_, err := runMaintenance(m, mk, evalMk, 1, 300, episodes)
		return err
	})
}

func TestDiscountedReportsStepAndResetFaults(t *testing.T) {
	e, err := NewInventoryEnv(DefaultInventory())
	if err != nil {
		t.Fatal(err)
	}
	policy := func([]float64) []float64 { return []float64{0} }
	if _, err := Discounted(stepFault{e}, policy, 1, 5, 0.9, 1); !errors.Is(err, errFault) {
		t.Errorf("step fault: %v", err)
	}
	if _, err := Discounted(e, policy, 0, 5, 0.9, 1); err == nil {
		t.Error("zero episodes accepted")
	}
	if _, err := Discounted(e, policy, 1, 0, 0.9, 1); err == nil {
		t.Error("zero horizon accepted")
	}
}

func TestScaledEnvironmentReportsItsFactory(t *testing.T) {
	bad := func() (env.Env, error) { return nil, errFault }
	if _, err := scaledTimed(bad)(); !errors.Is(err, errFault) {
		t.Errorf("factory fault: %v", err)
	}
	if _, err := scaledTimed(func() (env.Env, error) { return nil, nil })(); err == nil {
		t.Error("nil environment accepted")
	}
}

func TestEnvironmentsRejectNilRandomSources(t *testing.T) {
	h, err := NewHVACEnv(DefaultHVAC())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := h.Reset(nil); err == nil {
		t.Error("HVAC reset without a random source accepted")
	}
	m, err := NewMaintenanceEnv(DefaultMaintenance())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Reset(nil); err == nil {
		t.Error("maintenance reset without a random source accepted")
	}
}

func TestPricingRejectsBadExplorationSettings(t *testing.T) {
	if _, err := RunPricingTuned(1, 10, -1, 1); err == nil {
		t.Error("negative LinUCB exploration accepted")
	}
	if _, err := RunPricingTuned(1, 10, 1, -1); err == nil {
		t.Error("negative Thompson scale accepted")
	}
}
