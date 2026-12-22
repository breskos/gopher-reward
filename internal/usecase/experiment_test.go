package usecase

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The experiments run in full only in the report test. These runs are short:
// they check that every experiment returns a complete, finite report.

func TestMDPExperimentsReturnFiniteReports(t *testing.T) {
	inv, err := RunInventory(1, 400, 5)
	if err != nil {
		t.Fatal(err)
	}
	mnt, err := RunMaintenance(1, 400, 5)
	if err != nil {
		t.Fatal(err)
	}
	for name, r := range map[string]MDPReport{"inventory": inv, "maintenance": mnt} {
		for field, v := range map[string]float64{
			"optimal": r.Optimal, "baseline": r.Baseline.Mean, "learned": r.Learned.Mean, "random": r.Random.Mean,
		} {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				t.Fatalf("%s: %s is %v", name, field, v)
			}
		}
		if r.TrainSteps != 400 {
			t.Fatalf("%s: train steps %d, want 400", name, r.TrainSteps)
		}
	}
}

func TestHVACExperimentReturnsFiniteReport(t *testing.T) {
	r, err := RunHVAC(1, 400, 3)
	if err != nil {
		t.Fatal(err)
	}
	for field, v := range map[string]float64{
		"optimal": r.Optimal.Mean, "sac": r.SAC.Mean, "thermostat": r.Thermostat.Mean,
		"constant": r.Constant.Mean, "exact": r.OptimalExact,
	} {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			t.Fatalf("%s is %v", field, v)
		}
	}
}

func TestSpacesOfTheUseCaseEnvironments(t *testing.T) {
	inv, err := NewInventoryEnv(DefaultInventory())
	if err != nil {
		t.Fatal(err)
	}
	if inv.ObservationSpace() == nil || inv.ActionSpace() == nil {
		t.Fatal("inventory: nil space")
	}
	mnt, err := NewMaintenanceEnv(DefaultMaintenance())
	if err != nil {
		t.Fatal(err)
	}
	if mnt.ObservationSpace() == nil || mnt.ActionSpace() == nil {
		t.Fatal("maintenance: nil space")
	}
	hv, err := NewHVACEnv(DefaultHVAC())
	if err != nil {
		t.Fatal(err)
	}
	if hv.ObservationSpace() == nil || hv.ActionSpace() == nil {
		t.Fatal("hvac: nil space")
	}
	if DefaultChurn().Actions() != 3 {
		t.Fatalf("churn offers %d actions, want 3", DefaultChurn().Actions())
	}
}

func TestEvaluateChurnCoversEveryPolicy(t *testing.T) {
	c := DefaultChurn()
	rng := rand.New(rand.NewPCG(7, 7))
	data := c.Logged(rng, 3000, Randomized)
	trials, err := EvaluateChurn(data, 3)
	if err != nil {
		t.Fatal(err)
	}
	if want := len(ChurnPolicies()) * 3; len(trials) != want {
		t.Fatalf("%d trials, want %d (policies times estimators)", len(trials), want)
	}
	for _, tr := range trials {
		if math.IsNaN(tr.Value) || tr.Low > tr.Up {
			t.Fatalf("%s/%s: estimate %v, interval [%v, %v]", tr.Policy, tr.Estimate, tr.Value, tr.Low, tr.Up)
		}
	}
}
