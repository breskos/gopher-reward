package ope

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/internal/gate"
)

// TestSequentialEstimatorsOnTheChainGate is the gate of v0.22, version 2,
// declared before its run under method 2 of docs/gates.md. On a chain whose
// value of the target policy is known exactly, every confirmation seed s draws
// 50 independent logs of 100 episodes each (log i from rand.NewPCG(s, 1000+i),
// streams that version 1 did not use). The score of a seed is the distance of
// an estimator's mean over its 50 logs from the true value. Clauses, each
// judged by IQM and a share of 70 % of the seeds:
//   - PDIS, self-normalized IS and sequential DR: distance at most 0.05;
//   - the fitted Q-function's direct estimate: distance at most 5 % of the
//     true value;
//   - PDIS: the distance in standard errors of its mean at most 3 (unbiased).
//
// Version 1 ran the same clauses on one set of 50 logs and was met; its result
// is in docs/gates.md. The gate is skipped under -short, as the other gates are.
func TestSequentialEstimatorsOnTheChainGate(t *testing.T) {
	if testing.Short() {
		t.Skip("gate: run without -short")
	}
	m := newChainModel()
	truth := m.trueValue()
	const logs = 50
	type chainRun struct{ pdis, snpdis, dr, direct, pdisSE float64 }
	runs, err := gate.Run(gate.ConfirmSeeds, func(seed uint64) (chainRun, error) {
		var pdis, snpdis, dr, direct []float64
		for i := uint64(0); i < logs; i++ {
			data := simulate(rand.New(rand.NewPCG(seed, 1000+i)), 100, chainFlip)
			opt := SeqOptions{Gamma: chainDisc, Bootstrap: 10, Seed: seed*logs + i}
			p, err := PDIS(data, targetProbs, opt)
			if err != nil {
				return chainRun{}, err
			}
			sn, err := SelfNormalized(data, targetProbs, opt)
			if err != nil {
				return chainRun{}, err
			}
			q, err := FQE(context.Background(), data, targetProbs, FQEConfig{Gamma: chainDisc, Seed: seed*logs + i})
			if err != nil {
				return chainRun{}, err
			}
			d, err := SequentialDR(data, targetProbs, q, opt)
			if err != nil {
				return chainRun{}, err
			}
			dm, err := DirectMethod(data, targetProbs, q, opt)
			if err != nil {
				return chainRun{}, err
			}
			pdis = append(pdis, p.Value)
			snpdis = append(snpdis, sn.Value)
			dr = append(dr, d.Value)
			direct = append(direct, dm.Value)
		}
		dist := func(v []float64) float64 { return math.Abs(mean(v) - truth) }
		return chainRun{
			pdis: dist(pdis), snpdis: dist(snpdis), dr: dist(dr), direct: dist(direct),
			pdisSE: dist(pdis) / stderr(pdis),
		}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("true value %.4f", truth)
	pick := func(f func(chainRun) float64) []float64 {
		out := make([]float64, len(runs))
		for i, r := range runs {
			out[i] = f(r)
		}
		return out
	}
	judge := func(scores []float64, c gate.Criterion) {
		r, err := gate.Judge(gate.ConfirmSeeds, scores, c)
		if err != nil {
			t.Fatal(err)
		}
		gate.Assert(t, r)
	}
	judge(pick(func(r chainRun) float64 { return r.pdis }), gate.Criterion{Name: "PDIS distance from the true value", Threshold: 0.05, AtMost: true})
	judge(pick(func(r chainRun) float64 { return r.snpdis }), gate.Criterion{Name: "self-normalized IS distance from the true value", Threshold: 0.05, AtMost: true})
	judge(pick(func(r chainRun) float64 { return r.dr }), gate.Criterion{Name: "sequential DR distance from the true value", Threshold: 0.05, AtMost: true})
	judge(pick(func(r chainRun) float64 { return r.direct }), gate.Criterion{Name: "FQE direct method distance from the true value", Threshold: 0.05 * truth, AtMost: true})
	judge(pick(func(r chainRun) float64 { return r.pdisSE }), gate.Criterion{Name: "PDIS distance in standard errors", Threshold: 3, AtMost: true})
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
