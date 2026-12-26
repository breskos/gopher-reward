package usecase

import (
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/env"
)

// The tests in this file run the experiments with few rounds in short mode.
// They check the shape and the invariants of the results; the quality of the
// learners is checked by the long tests next to them.

func TestPricingTunedReportsEveryLearner(t *testing.T) {
	res, err := RunPricingTuned(3, 200, 1, PricingScale)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"epsilon-greedy", "linucb", "thompson"}
	if len(res) != len(want) {
		t.Fatalf("%d learners, want %d", len(res), len(want))
	}
	for i, r := range res {
		if r.Name != want[i] {
			t.Errorf("learner %d is %q, want %q", i, r.Name, want[i])
		}
		// Regret is measured against the best price, so it is never negative.
		if !(r.Regret >= 0) || !(r.LastRegret >= 0) || math.IsInf(r.Regret, 0) {
			t.Errorf("%s: regret %v, last %v", r.Name, r.Regret, r.LastRegret)
		}
	}
	again, err := RunPricingTuned(3, 200, 1, PricingScale)
	if err != nil {
		t.Fatal(err)
	}
	for i := range res {
		if res[i] != again[i] {
			t.Errorf("%s differs between two runs with one seed: %+v and %+v", res[i].Name, res[i], again[i])
		}
	}
}

func TestPricingCandidatesAndTheirEstimates(t *testing.T) {
	p := DefaultPricing()
	cands := p.PricingCandidates()
	if len(cands) != p.Actions()+1 {
		t.Fatalf("%d candidates, want one per price and the oracle", len(cands))
	}
	if !strings.HasPrefix(cands[0].Name, "fixed price ") || !strings.Contains(cands[len(cands)-1].Name, "oracle") {
		t.Errorf("candidate names %q and %q", cands[0].Name, cands[len(cands)-1].Name)
	}
	for _, c := range cands {
		for seg := range 2 {
			sum := 0.0
			for _, v := range c.Probs(seg) {
				sum += v
			}
			if math.Abs(sum-1) > 1e-12 {
				t.Fatalf("%s: probabilities of segment %d sum to %v", c.Name, seg, sum)
			}
		}
	}
	trials, err := p.EvaluatePricing(p.LogPricing(5, 600), 5)
	if err != nil {
		t.Fatal(err)
	}
	if len(trials) != 3*len(cands) {
		t.Fatalf("%d trials, want three estimators for each of %d candidates", len(trials), len(cands))
	}
	for _, tr := range trials {
		if !(tr.Low <= tr.Value && tr.Value <= tr.Up) || math.IsNaN(tr.Truth) {
			t.Errorf("%s %s: value %v outside [%v, %v] or truth %v", tr.Name, tr.Estimate, tr.Value, tr.Low, tr.Up, tr.Truth)
		}
	}
	if _, err := p.EvaluatePricing(nil, 5); err == nil {
		t.Error("an empty log was accepted")
	}
}

// TestTrainMDPKeepsTheBestCheckpoint trains long enough for the checkpoints of
// KeepBest to be judged on their own environment.
func TestTrainMDPKeepsTheBestCheckpoint(t *testing.T) {
	in := DefaultInventory()
	res, err := trainMDP(func() (env.Env, error) { return NewInventoryEnv(in) }, 0.95, 1200, 2)
	if err != nil {
		t.Fatal(err)
	}
	if res.Steps != 1200 || res.Q == nil {
		t.Fatalf("steps %d, network %v", res.Steps, res.Q != nil)
	}
	if res.BestStep <= 0 || res.BestStep > 1200 || res.BestStep%100 != 0 {
		t.Fatalf("best step %d; the checks run every 100 steps", res.BestStep)
	}
}
