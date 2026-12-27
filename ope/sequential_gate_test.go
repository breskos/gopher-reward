package ope

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

// TestSequentialEstimatorsOnTheChainGate is the gate of v0.22. On a chain whose
// value of the target policy is known exactly, over 50 independent logs of 100
// episodes each:
//   - the mean of PDIS, self-normalized IS and sequential DR is within 0.05 of
//     the true value;
//   - the mean of the fitted Q-function's direct estimate is within 5 % of it;
//   - the mean of PDIS is within three standard errors of the true value.
//
// The gate is skipped under -short, as the other gates are.
func TestSequentialEstimatorsOnTheChainGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: run without -short")
	}
	m := newChainModel()
	truth := m.trueValue()
	const logs = 50
	var pdis, snpdis, dr, direct []float64
	for i := 0; i < logs; i++ {
		data := simulate(rand.New(rand.NewPCG(uint64(100+i), 22)), 100, chainFlip)
		opt := SeqOptions{Gamma: chainDisc, Bootstrap: 10, Seed: uint64(i)}
		p, err := PDIS(data, targetProbs, opt)
		if err != nil {
			t.Fatal(err)
		}
		sn, err := SelfNormalized(data, targetProbs, opt)
		if err != nil {
			t.Fatal(err)
		}
		q, err := FQE(context.Background(), data, targetProbs, FQEConfig{Gamma: chainDisc, Seed: uint64(i)})
		if err != nil {
			t.Fatal(err)
		}
		d, err := SequentialDR(data, targetProbs, q, opt)
		if err != nil {
			t.Fatal(err)
		}
		dm, err := DirectMethod(data, targetProbs, q, opt)
		if err != nil {
			t.Fatal(err)
		}
		pdis = append(pdis, p.Value)
		snpdis = append(snpdis, sn.Value)
		dr = append(dr, d.Value)
		direct = append(direct, dm.Value)
	}

	check := func(name string, values []float64, tol float64) {
		mean := mean(values)
		if math.Abs(mean-truth) > tol {
			t.Errorf("%s: mean %.4f, true value %.4f: off by %.4f, want within %.4f", name, mean, truth, mean-truth, tol)
		}
		t.Logf("%s: mean %.4f (true %.4f)", name, mean, truth)
	}
	check("PDIS", pdis, 0.05)
	check("self-normalized IS", snpdis, 0.05)
	check("sequential DR", dr, 0.05)
	check("FQE direct method", direct, 0.05*truth)

	se := stderr(pdis)
	if bias := math.Abs(mean(pdis) - truth); bias > 3*se {
		t.Errorf("PDIS bias %.4f exceeds three standard errors (%.4f)", bias, 3*se)
	}
}

func mean(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// stderr is the standard error of the mean of the values.
func stderr(v []float64) float64 {
	m := mean(v)
	ss := 0.0
	for _, x := range v {
		ss += (x - m) * (x - m)
	}
	return math.Sqrt(ss/float64(len(v)-1)) / math.Sqrt(float64(len(v)))
}
