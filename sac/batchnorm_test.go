package sac

import (
	"bytes"
	"context"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/transition"
)

// paperBatchNorm is the batch renormalization of the CrossQ paper, with a
// warm-up short enough for the tests to reach the renormalization.
var paperBatchNorm = nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 5}

// bnEnsemble returns an ensemble of two CrossQ critics with batch
// normalization for states of size 3 and one action, and a batch of n
// transitions, every third terminal.
func bnEnsemble(t *testing.T, n int, explore uint64) (*ensemble, []transition.Transition) {
	t.Helper()
	bn := paperBatchNorm
	cfg, err := Config{TotalSteps: 100, CrossQ: true, BatchNorm: &bn, Hidden: []int{8, 8}, Beta1: 0.5}.withDefaults(1)
	if err != nil {
		t.Fatal(err)
	}
	netRng := rand.New(rand.NewPCG(1, 2))
	actor, err := nn.New(nn.Config{Inputs: 3, Hidden: []int{8}, Outputs: 2, HiddenActivation: nn.ReLU, OutputActivation: nn.Linear, Rand: netRng})
	if err != nil {
		t.Fatal(err)
	}
	e := newEnsemble(cfg, infer.NewCache(), actor, 3, 1, []float64{0}, []float64{2}, netRng, rand.New(rand.NewPCG(explore, 9)))
	rng := rand.New(rand.NewPCG(3, 4))
	batch := make([]transition.Transition, n)
	for i := range batch {
		s := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		s2 := []float64{rng.NormFloat64() + 1, rng.NormFloat64(), rng.NormFloat64()}
		batch[i] = transition.Transition{State: s, Action: []float64{rng.Float64()*4 - 2}, Reward: rng.NormFloat64(),
			NextState: s2, Done: i%3 == 0, Probability: 1}
	}
	return e, batch
}

// The critic update of CrossQ with batch normalization, rebuilt step by step
// from the paper on copies of the critics: one batch of the (s, a) and the
// (s', a') rows, the target from the lowest critic of the (s', a') rows with the
// batch's statistics, the mean squared error over the (s, a) rows. The critics
// of updateBatchNorm must equal the copies bit for bit.
func TestCrossQBatchNormCriticUpdateMatchesTheMethod(t *testing.T) {
	const n, alpha = 12, 0.2
	e, batch := bnEnsemble(t, n, 7)
	copies := []*nn.Network{e.critics[0].Clone(), e.critics[1].Clone()}
	steps := []nn.Step{newStep(e.cfg, rand.New(rand.NewPCG(1, 1))), newStep(e.cfg, rand.New(rand.NewPCG(1, 1)))}
	rng := rand.New(rand.NewPCG(7, 9)) // the same draws as the ensemble's
	for range 8 {
		// The method, on the copies.
		var xs [][]float64
		for _, tr := range batch {
			xs = append(xs, append(append([]float64{}, tr.State...), tr.Action...))
		}
		logps := make([]float64, n)
		for i, tr := range batch {
			y, err := e.actor.Predict(tr.NextState)
			if err != nil {
				t.Fatal(err)
			}
			eps := []float64{rng.NormFloat64()}
			a, u := make([]float64, 1), make([]float64, 1)
			logps[i] = squashInto(a, u, y, eps, e.center, e.scale)
			xs = append(xs, append(append([]float64{}, tr.NextState...), a...))
		}
		low := make([]float64, n)
		for k, c := range copies {
			if _, _, err := c.BatchInputGradients(xs, func(ys, _ [][]float64) float64 {
				for i := range n {
					if k == 0 || ys[n+i][0] < low[i] {
						low[i] = ys[n+i][0]
					}
				}
				return 0
			}, nn.BatchStatistics); err != nil {
				t.Fatal(err)
			}
		}
		for k, c := range copies {
			if _, err := c.TrainBatchGradients(xs, func(ys, dzs [][]float64) float64 {
				for i, tr := range batch {
					y := tr.Reward
					if !tr.Done {
						y += e.cfg.Gamma * (low[i] - alpha*logps[i])
					}
					// The mean over the n rows of (s, a): the network divides by 2n.
					dzs[i][0] = float64(2*n) / float64(n) * (ys[i][0] - y)
				}
				return 0
			}, steps[k]); err != nil {
				t.Fatal(err)
			}
		}
		// The ensemble.
		if err := e.updateBatchNorm(batch, alpha); err != nil {
			t.Fatal(err)
		}
	}
	probe := []float64{0.3, -0.2, 0.5, 0.7}
	for k := range copies {
		want, _ := copies[k].Predict(probe)
		got, _ := e.critics[k].Predict(probe)
		if got[0] != want[0] {
			t.Fatalf("critic %d: %v, the method gives %v", k, got[0], want[0])
		}
		if bn := e.critics[k].Layers[0].Batch; bn == nil || bn.Steps != 8 {
			t.Fatalf("critic %d has no batch normalization or the wrong count of updates", k)
		}
	}
}

// Both halves of the batch reach the statistics: after one update the running
// mean of the first state input is the step of the momentum towards the mean
// over the (s, a) and (s', a') rows, whose next states are shifted by one.
func TestCrossQBatchNormSharesTheStatisticsOfBothHalves(t *testing.T) {
	const n = 10
	e, batch := bnEnsemble(t, n, 7)
	if err := e.updateBatchNorm(batch, 0.1); err != nil {
		t.Fatal(err)
	}
	var mean float64
	for _, tr := range batch {
		mean += tr.State[0] + tr.NextState[0]
	}
	mean /= 2 * n
	want := (1 - nn.DefaultBatchNormMomentum) * mean
	got := e.critics[0].Layers[0].Batch.Mean[0]
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("running mean %v, want %v from the %d rows of both halves", got, want, 2*n)
	}
}

// A run of CrossQ with batch normalization trains, the critics have it and
// the actor has none, and the run repeats bit for bit and resumes exactly from
// every checkpoint, running statistics and optimizer moments included.
func TestCrossQBatchNormRunsAndResumesExactly(t *testing.T) {
	bn := paperBatchNorm
	cfg := Config{TotalSteps: 900, Warmup: 200, BatchSize: 32, Hidden: []int{16, 16}, Seed: 4,
		CrossQ: true, Beta1: 0.5, BatchNorm: &bn, CheckpointEvery: 300}
	var cps []*Checkpoint
	cfg.OnCheckpoint = func(c *Checkpoint) error { cps = append(cps, c); return nil }
	pend := func() *envs.Pendulum {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	full, err := Train(context.Background(), pend(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range full.Returns {
		if math.IsNaN(r) || math.IsInf(r, 0) {
			t.Fatalf("return %v", r)
		}
	}
	if len(cps) == 0 {
		t.Fatal("no checkpoints")
	}
	again := cfg
	again.CheckpointEvery, again.OnCheckpoint = 0, nil
	second, err := Train(context.Background(), pend(), again)
	if err != nil {
		t.Fatal(err)
	}
	requireSameSAC(t, full, second)
	for _, cp := range cps {
		var buf bytes.Buffer
		if err := cp.Write(&buf); err != nil {
			t.Fatal(err)
		}
		back, err := ReadCheckpoint(&buf)
		if err != nil {
			t.Fatal(err)
		}
		got, err := Resume(context.Background(), pend(), again, back)
		if err != nil {
			t.Fatalf("resume from %d steps: %v", cp.Steps, err)
		}
		requireSameSAC(t, full, got)
	}
	// A checkpoint of critics with batch normalization does not resume as
	// layer normalization, and the other way round.
	layer := again
	layer.BatchNorm = nil
	if _, err := Resume(context.Background(), pend(), layer, roundTripSAC(t, cps[0])); err == nil {
		t.Error("a checkpoint with batch normalization resumed with layer normalization")
	}
}

func TestCrossQBatchNormChecks(t *testing.T) {
	bn := paperBatchNorm
	bad := nn.BatchNorm{Momentum: 2}
	for name, cfg := range map[string]Config{
		"without CrossQ": {BatchNorm: &bn},
		"with quantiles": {CrossQ: true, Quantiles: 5, BatchNorm: &bn},
		"bad momentum":   {CrossQ: true, BatchNorm: &bad},
	} {
		p, err := envs.NewPendulum(nil)
		if err != nil {
			t.Fatal(err)
		}
		cfg.TotalSteps = 10
		if _, err := Train(context.Background(), p, cfg); err == nil || !strings.Contains(err.Error(), "BatchNorm") {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// A restored critic must normalize as the config builds it: the same layers,
// layer normalization in the same places, batch normalization with the same
// settings.
func TestSameNormalizationTellsTheForms(t *testing.T) {
	mk := func(ln bool, bn *nn.BatchNorm, hidden ...int) *nn.Network {
		n, err := nn.New(nn.Config{Inputs: 3, Hidden: hidden, Outputs: 1, LayerNorm: ln, BatchNorm: bn, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	bn := paperBatchNorm
	other := paperBatchNorm
	other.RMax = 2
	want := mk(false, &bn, 4, 4)
	if err := sameNormalization(mk(false, &bn, 4, 4), want); err != nil {
		t.Fatalf("the same form: %v", err)
	}
	for name, got := range map[string]*nn.Network{
		"layers":   mk(false, &bn, 4),
		"layer":    mk(true, nil, 4, 4),
		"plain":    mk(false, nil, 4, 4),
		"settings": mk(false, &other, 4, 4),
	} {
		if err := sameNormalization(got, want); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := sameNormalization(mk(false, nil, 4), mk(true, nil, 4)); err == nil {
		t.Error("a network without layer normalization was accepted for one with it")
	}
}
