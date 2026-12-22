package eval

import (
	"context"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/transition"
)

func TestRunRunningMeanIsCumulative(t *testing.T) {
	c, _ := envs.NewBandit([]float64{0.5}, nil)
	s, err := Run(context.Background(), c, func([]float64) []float64 { return []float64{0} },
		Config{Episodes: 200, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for i, r := range s.Returns {
		sum += r
		want := sum / float64(i+1)
		if math.Abs(s.Running[i]-want) > 1e-12 {
			t.Fatalf("running mean after episode %d = %v, want %v", i, s.Running[i], want)
		}
	}
	if math.Abs(s.MeanReturn-s.Running[len(s.Running)-1]) > 1e-12 {
		t.Fatal("MeanReturn differs from the last running mean")
	}
}

func TestRunDifferentSeedsDiffer(t *testing.T) {
	run := func(seed uint64) []float64 {
		c, _ := envs.NewBandit([]float64{0.5}, nil)
		s, err := Run(context.Background(), c, func([]float64) []float64 { return []float64{0} },
			Config{Episodes: 50, Seed: seed})
		if err != nil {
			t.Fatal(err)
		}
		return s.Returns
	}
	a, b := run(1), run(2)
	same := true
	for i := range a {
		if a[i] != b[i] {
			same = false
		}
	}
	if same {
		t.Fatal("two seeds gave identical episodes")
	}
}

func TestRunLogOverflowKeepsMostRecent(t *testing.T) {
	c, _ := envs.NewChain(3, nil)
	log, _ := transition.NewLog(5)
	if _, err := Run(context.Background(), c, func([]float64) []float64 { return []float64{1} },
		Config{Episodes: 10, Seed: 1, Log: log}); err != nil {
		t.Fatal(err)
	}
	if log.Len() != 5 {
		t.Fatalf("log length %d, want capacity 5", log.Len())
	}
	last := log.Snapshot()[4]
	if !last.Done || last.NextState[0] != 2 {
		t.Fatalf("most recent transition = %+v", last)
	}
}

func TestRunStopsAtMaxStepsWithoutDone(t *testing.T) {
	c, _ := envs.NewChain(10, nil)
	rng := rand.New(rand.NewPCG(1, 1))
	s, err := Run(context.Background(), c, func([]float64) []float64 {
		return []float64{float64(rng.IntN(2))}
	}, Config{Episodes: 3, Seed: 1, MaxSteps: 7})
	if err != nil {
		t.Fatal(err)
	}
	for _, n := range s.Lengths {
		if n > 7 {
			t.Fatalf("episode of %d steps exceeds MaxSteps 7", n)
		}
	}
}

func TestRunReportsPolicyErrorWithStep(t *testing.T) {
	c, _ := envs.NewChain(5, nil)
	calls := 0
	_, err := Run(context.Background(), c, func([]float64) []float64 {
		calls++
		if calls == 3 {
			return []float64{9}
		}
		return []float64{1}
	}, Config{Episodes: 1, Seed: 1})
	if err == nil || !strings.Contains(err.Error(), "step 2") {
		t.Fatalf("error = %v, want one naming step 2", err)
	}
}

func TestPrequentialMatchesBatchMean(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	var p Prequential
	var values []float64
	for range 1000 {
		v := rng.NormFloat64()*3 + 1
		values = append(values, v)
		p.Add(v)
	}
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	if math.Abs(p.Mean()-sum/float64(len(values))) > 1e-9 {
		t.Fatalf("prequential mean %v, batch mean %v", p.Mean(), sum/float64(len(values)))
	}
	if p.Count() != 1000 {
		t.Fatalf("count = %d", p.Count())
	}
}
