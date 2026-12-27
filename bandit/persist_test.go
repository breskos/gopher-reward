package bandit

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

type unknown struct{ Learner }

func trainedLearners(t *testing.T) map[string]Learner {
	t.Helper()
	cfg := Config{Actions: 3, Dim: 2, Seed: 7}
	eg, err := NewEpsilonGreedy(cfg, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	lu, err := NewLinUCB(cfg, 1.5)
	if err != nil {
		t.Fatal(err)
	}
	th, err := NewThompson(cfg, 0.8)
	if err != nil {
		t.Fatal(err)
	}
	out := map[string]Learner{"epsilon_greedy": eg, "linucb": lu, "thompson": th}
	for name, l := range out {
		for i := range 300 {
			x := []float64{1, float64(i%7) / 7}
			a := i % 3
			r := float64((a+i)%3) / 2
			if err := l.Update(x, a, r); err != nil {
				t.Fatalf("%s: update: %v", name, err)
			}
		}
	}
	return out
}

// A learner loaded from its saved state makes the same choices and the same
// probabilities as the original, from the same point on.
func TestSaveLoadContinuesExactly(t *testing.T) {
	for name, l := range trainedLearners(t) {
		var buf bytes.Buffer
		if err := Write(&buf, l); err != nil {
			t.Fatalf("%s: save: %v", name, err)
		}
		loaded, err := Read(&buf)
		if err != nil {
			t.Fatalf("%s: load: %v", name, err)
		}
		if loaded.Actions() != l.Actions() {
			t.Fatalf("%s: actions %d, want %d", name, loaded.Actions(), l.Actions())
		}
		for _, x := range [][]float64{{1, 0}, {1, 0.5}, {1, 1}} {
			want, _ := l.Probabilities(x)
			got, _ := loaded.Probabilities(x)
			for k := range want {
				if math.Abs(want[k]-got[k]) > 1e-12 {
					t.Fatalf("%s: probabilities %v, want %v", name, got, want)
				}
			}
		}
		for i := range 50 {
			x := []float64{1, float64(i%5) / 5}
			a, errA := l.Act(x)
			b, errB := loaded.Act(x)
			if errA != nil || errB != nil {
				t.Fatalf("%s: act: %v %v", name, errA, errB)
			}
			if a != b {
				t.Fatalf("%s: step %d chose %+v after loading, %+v originally", name, i, b, a)
			}
			if err := l.Update(x, a.Action, 1); err != nil {
				t.Fatal(err)
			}
			if err := loaded.Update(x, b.Action, 1); err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestSaveRejectsForeignLearner(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, unknown{}); err == nil {
		t.Fatal("saved a learner of another type")
	}
}

func TestLoadRejectsCorruptState(t *testing.T) {
	eg, _ := NewEpsilonGreedy(Config{Actions: 2, Dim: 1, Seed: 1}, 0.1)
	var buf bytes.Buffer
	if err := Write(&buf, eg); err != nil {
		t.Fatal(err)
	}
	good := buf.String()

	mutate := func(f func(map[string]any)) string {
		var m map[string]any
		if err := json.Unmarshal([]byte(good), &m); err != nil {
			t.Fatal(err)
		}
		f(m)
		b, _ := json.Marshal(m)
		return string(b)
	}
	cases := map[string]string{
		"not json":        "{",
		"unknown kind":    mutate(func(m map[string]any) { m["kind"] = "sarsa" }),
		"missing models":  mutate(func(m map[string]any) { m["models"] = []any{} }),
		"bad epsilon":     mutate(func(m map[string]any) { m["param"] = 2.0 }),
		"bad random seed": mutate(func(m map[string]any) { m["rng"] = []byte{1, 2} }),
	}
	for name, s := range cases {
		if _, err := Read(strings.NewReader(s)); err == nil {
			t.Errorf("%s: loaded", name)
		}
	}
}
