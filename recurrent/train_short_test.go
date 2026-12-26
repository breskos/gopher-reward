package recurrent

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/envs"
)

// TestDiscreteTrainingRunsAndIsDeterministic trains both cells briefly on the
// delayed cue in short mode: the counters add up, the same seed gives the same
// returns, and the greedy accuracy is a probability. Learning is checked by
// TestRecurrentPPORemembersTheCue.
func TestDiscreteTrainingRunsAndIsDeterministic(t *testing.T) {
	for _, cell := range []string{"gru", "lstm"} {
		t.Run(cell, func(t *testing.T) {
			cfg := Config{TotalSteps: 600, Cell: cell, Hidden: 8, EpisodesPerUpdate: 4, Epochs: 2, MiniBatch: 2, Seed: 3}
			var runs [2]*Result
			for i := range runs {
				e, err := envs.NewDelayedCue(2, nil)
				if err != nil {
					t.Fatal(err)
				}
				res, err := Train(context.Background(), e, cfg)
				if err != nil {
					t.Fatal(err)
				}
				runs[i] = res
			}
			a, b := runs[0], runs[1]
			if a.Steps < cfg.TotalSteps || len(a.Returns) == 0 || len(a.Returns)%cfg.EpisodesPerUpdate != 0 {
				t.Fatalf("steps %d, %d returns", a.Steps, len(a.Returns))
			}
			if a.Steps != b.Steps || len(a.Returns) != len(b.Returns) {
				t.Fatalf("two runs with one seed differ: %d and %d steps", a.Steps, b.Steps)
			}
			for i := range a.Returns {
				if a.Returns[i] != b.Returns[i] {
					t.Fatalf("return %d differs: %v and %v", i, a.Returns[i], b.Returns[i])
				}
			}
			e, _ := envs.NewDelayedCue(2, nil)
			acc, err := Evaluate(e, a.Policy, 20, 9)
			if err != nil {
				t.Fatal(err)
			}
			if acc < 0 || acc > 1 {
				t.Fatalf("accuracy %v is not a probability", acc)
			}
		})
	}
}

// ppoLoss is the loss ppoGrad differentiates, as a function of the logits.
func ppoLoss(z []float64, a int, adv, oldP, eps, beta float64) float64 {
	p := softmax(z)
	r := p[a] / oldP
	clip := math.Min(math.Max(r, 1-eps), 1+eps)
	h := 0.0
	for _, v := range p {
		h -= v * math.Log(v)
	}
	return -math.Min(r*adv, clip*adv) - beta*h
}

func TestPPOGradMatchesFiniteDifferences(t *testing.T) {
	z := []float64{0.4, -0.3, 0.1}
	p := softmax(z)
	for _, c := range []struct {
		name      string
		a         int
		adv, oldP float64
	}{
		{"inside, positive", 0, 1.2, p[0] * 1.05},
		{"inside, negative", 2, -0.8, p[2] * 0.95},
		{"clipped above", 1, 1.0, p[1] / 1.5},
		{"clipped below", 1, -1.0, p[1] / 0.6},
		{"past the clip against the advantage", 0, -1.0, p[0] / 1.5},
	} {
		const eps, beta, h = 0.2, 0.01, 1e-6
		r := p[c.a] / c.oldP
		got := ppoGrad(p, c.a, c.adv, r, eps, beta)
		for i := range z {
			up := append([]float64(nil), z...)
			down := append([]float64(nil), z...)
			up[i] += h
			down[i] -= h
			want := (ppoLoss(up, c.a, c.adv, c.oldP, eps, beta) - ppoLoss(down, c.a, c.adv, c.oldP, eps, beta)) / (2 * h)
			if math.Abs(got[i]-want) > 1e-6 {
				t.Fatalf("%s: dz[%d] = %v, numeric %v", c.name, i, got[i], want)
			}
		}
	}
}

func TestGAEOfAKnownEpisode(t *testing.T) {
	ep := []step{{reward: 1}, {reward: 0}, {reward: 2}}
	values := [][]float64{{0.5}, {1}, {1.5}}
	const gamma, lambda = 0.9, 0.8
	got := gae(ep, values, gamma, lambda)
	d2 := 2 - 1.5
	d1 := 0 + gamma*1.5 - 1
	d0 := 1 + gamma*1 - 0.5
	want := []float64{d0 + gamma*lambda*(d1+gamma*lambda*d2), d1 + gamma*lambda*d2, d2}
	for k := range want {
		if math.Abs(got.adv[k]-want[k]) > 1e-12 || math.Abs(got.ret[k]-(want[k]+values[k][0])) > 1e-12 {
			t.Fatalf("step %d: advantage %v and return %v, want %v and %v", k, got.adv[k], got.ret[k], want[k], want[k]+values[k][0])
		}
	}
}

func TestSampleIndexAndArgmax(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	// Probabilities that do not reach one fall back on the last action.
	if got := sampleIndex(rng, []float64{0, 0}); got != 1 {
		t.Errorf("sampleIndex of zeros = %d, want the last index", got)
	}
	if got := sampleIndex(rng, []float64{0, 1, 0}); got != 1 {
		t.Errorf("sampleIndex of a point mass = %d", got)
	}
	if got := argmax([]float64{0.1, 0.7, 0.7, 0.2}); got != 1 {
		t.Errorf("argmax = %d, want the first maximum", got)
	}
}
