package sac

import (
	"context"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestBeta1MustBeInsideZeroAndOne(t *testing.T) {
	e, err := envs.NewPendulum(nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range []float64{-0.1, 1, 1.5} {
		if _, err := Train(context.Background(), e, Config{TotalSteps: 100, Beta1: b}); err == nil {
			t.Fatalf("Beta1 %v must be refused", b)
		}
	}
}

// Zero takes 0.9, the Adam default, so the run is the same as with 0.9 set
// explicitly; the classic learner keeps its behaviour.
func TestBeta1ZeroIsTheAdamDefault(t *testing.T) {
	run := func(b float64) []float64 {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, Config{TotalSteps: 600, Warmup: 100, BatchSize: 32, Hidden: []int{8}, Seed: 3, Beta1: b})
		if err != nil {
			t.Fatal(err)
		}
		return res.Returns
	}
	a, b := run(0), run(0.9)
	if len(a) == 0 || len(a) != len(b) {
		t.Fatalf("episodes %d and %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("episode %d: %v with the default, %v with 0.9", i, a[i], b[i])
		}
	}
}
