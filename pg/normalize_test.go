package pg

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

func TestNewValueScaleCentresAndScales(t *testing.T) {
	v := newValueScale([]float64{-100, -200, -300})
	if math.Abs(v.mean+200) > 1e-12 {
		t.Fatalf("mean %v, want -200", v.mean)
	}
	scaled := v.scaleAll([]float64{-100, -200, -300})
	mean, sq := 0.0, 0.0
	for _, s := range scaled {
		mean += s
		sq += s * s
	}
	mean /= 3
	if math.Abs(mean) > 1e-12 || math.Abs(sq/3-1) > 1e-12 {
		t.Fatalf("scaled returns have mean %v and variance %v, want 0 and 1", mean, sq/3)
	}
	for _, r := range []float64{-100, -250, 7} {
		if got := v.unscale((r - v.mean) / v.std); math.Abs(got-r) > 1e-9 {
			t.Fatalf("unscale(scale(%v)) = %v", r, got)
		}
	}
}

func TestNewValueScaleKeepsConstantReturns(t *testing.T) {
	for _, rs := range [][]float64{{-3, -3, -3}, {}} {
		v := newValueScale(rs)
		if v.std != 1 {
			t.Fatalf("returns %v: std %v, want 1", rs, v.std)
		}
	}
	if v := (valueScale{mean: 0, std: 1}); v.unscale(2.5) != 2.5 {
		t.Fatal("the identity scale must not change outputs")
	}
}

// With NormalizeValues the critic learns the returns' scale; the run must stay
// finite and reproducible, and the default must leave the old behaviour alone.
func TestNormalizeValuesRunsAndIsReproducible(t *testing.T) {
	run := func(normalize bool) *Result {
		e, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Train(context.Background(), e, Config{Method: TRPO, TotalSteps: 4096, Rollout: 1024, Seed: 5, Hidden: []int{16}, NormalizeValues: normalize}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return res
	}
	a, b := run(true), run(true)
	if len(a.Returns) == 0 || len(a.Returns) != len(b.Returns) {
		t.Fatalf("episodes %d and %d", len(a.Returns), len(b.Returns))
	}
	for i := range a.Returns {
		if a.Returns[i] != b.Returns[i] || math.IsNaN(a.Returns[i]) {
			t.Fatalf("episode %d: %v and %v", i, a.Returns[i], b.Returns[i])
		}
	}
	if c := run(false); len(c.Returns) == 0 {
		t.Fatal("the default run finished no episode")
	}
}
