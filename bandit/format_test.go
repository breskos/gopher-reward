package bandit

import (
	"bytes"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredLearnersFormatV1 reads the stored files of the three learners (see
// internal/formattest) and compares their estimates, probabilities, counts and
// the next choice with the stored values: a loaded learner continues as the
// saved one would have.
func TestStoredLearnersFormatV1(t *testing.T) {
	cfg := Config{Actions: 3, Dim: 2, Seed: 7}
	build := map[string]func() (Learner, error){
		"epsilon-greedy": func() (Learner, error) { return NewEpsilonGreedy(cfg, 0.2) },
		"linucb":         func() (Learner, error) { return NewLinUCB(cfg, 0.5) },
		"thompson":       func() (Learner, error) { return NewThompson(cfg, 0.3) },
	}
	for name, mk := range build {
		t.Run(name, func(t *testing.T) {
			file := "learner-v1-" + name + ".json"
			if *formattest.Update {
				l, err := mk()
				if err != nil {
					t.Fatal(err)
				}
				rng := rand.New(rand.NewPCG(1, 2))
				for i := 0; i < 60; i++ {
					x := []float64{rng.Float64()*2 - 1, 1}
					c, err := l.Act(x)
					if err != nil {
						t.Fatal(err)
					}
					r := 0.3*float64(c.Action) + x[0]*float64(c.Action-1) + 0.1*rng.NormFloat64()
					if err := l.Update(x, c.Action, r); err != nil {
						t.Fatal(err)
					}
				}
				var buf bytes.Buffer
				if err := Write(&buf, l); err != nil {
					t.Fatal(err)
				}
				formattest.Write(t, file, buf.Bytes())
			}
			loaded, err := Read(bytes.NewReader(formattest.Read(t, file)))
			if err != nil {
				t.Fatalf("a stored learner of version 1 no longer reads: %v", err)
			}
			l, ok := loaded.(interface {
				Learner
				Estimate(x []float64) ([]float64, error)
				Count(action int) (int, error)
			})
			if !ok {
				t.Fatalf("loaded %T, which has no estimates", loaded)
			}
			var got []float64
			for _, x := range formattest.Cut(2) {
				est, err := l.Estimate(x)
				if err != nil {
					t.Fatal(err)
				}
				p, err := l.Probabilities(x)
				if err != nil {
					t.Fatal(err)
				}
				got = append(append(got, est...), p...)
			}
			for a := 0; a < cfg.Actions; a++ {
				n, err := l.Count(a)
				if err != nil {
					t.Fatal(err)
				}
				got = append(got, float64(n))
			}
			c, err := l.Act(formattest.Probes[0][:2])
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, float64(c.Action), c.Probability)
			formattest.Values(t, "learner-v1-"+name+".values.json", got, 1e-9)
		})
	}
}
