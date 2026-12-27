package bandit

import (
	"bytes"
	"encoding/json"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// featureRounds plays rounds of three candidates with two features against a
// learner of feature vectors and returns the chosen candidates.
func featureRounds(t *testing.T, l interface {
	Act([][]float64) (Choice, error)
	Update([]float64, float64) error
}, rounds int, seed uint64) []int {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []int
	for range rounds {
		fs := [][]float64{{rng.Float64(), 1}, {rng.Float64(), 0.5}, {rng.Float64(), 0}}
		c, err := l.Act(fs)
		if err != nil {
			t.Fatal(err)
		}
		f := fs[c.Action]
		if err := l.Update(f, f[0]-0.3*f[1]+0.05*rng.NormFloat64()); err != nil {
			t.Fatal(err)
		}
		out = append(out, c.Action)
	}
	return out
}

// intervalRounds plays rounds against an Interval bandit with a peaked reward
// and returns the actions.
func intervalRounds(t *testing.T, b *Interval, rounds int, seed uint64) []float64 {
	t.Helper()
	rng := rand.New(rand.NewPCG(seed, 9))
	var out []float64
	for range rounds {
		x := b.Act().Action
		if err := b.Update(x, 1-(x-0.7)*(x-0.7)+0.05*rng.NormFloat64()); err != nil {
			t.Fatal(err)
		}
		out = append(out, x)
	}
	return out
}

func neuralCfg() NeuralConfig {
	return NeuralConfig{Dim: 2, Hidden: []int{6, 4}, Alpha: 0.5, TrainEvery: 15, Epochs: 3, BatchSize: 8, MaxData: 40, Seed: 3}
}

func intervalCfg() IntervalConfig {
	return IntervalConfig{Low: 0, High: 1, Leaves: 2, SplitAfter: 8, MaxDepth: 4, Alpha: 0.5, Epsilon: 0.1, Seed: 4}
}

// A learner written after some rounds and read back makes the same choices in
// the next rounds as the learner that went on, and ends in the same state.
func TestSavedFeatureAndIntervalLearnersContinueExactly(t *testing.T) {
	shared, _ := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: 0.4})
	featureRounds(t, shared, 30, 1)
	var buf bytes.Buffer
	if err := shared.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadSharedLinUCB(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := featureRounds(t, shared, 30, 2), featureRounds(t, back, 30, 2); !slices.Equal(a, b) {
		t.Fatalf("shared LinUCB: %v after a read, want %v", b, a)
	}
	if !slices.Equal(shared.Coefficients(), back.Coefficients()) {
		t.Fatal("shared LinUCB: coefficients differ")
	}

	neural, err := NewNeuralLinear(neuralCfg())
	if err != nil {
		t.Fatal(err)
	}
	featureRounds(t, neural, 50, 1) // more than MaxData, three trainings and a partial count
	buf.Reset()
	if err := neural.Write(&buf); err != nil {
		t.Fatal(err)
	}
	nback, err := ReadNeuralLinear(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := featureRounds(t, neural, 40, 2), featureRounds(t, nback, 40, 2); !slices.Equal(a, b) {
		t.Fatalf("neural-linear: %v after a read, want %v", b, a)
	}
	probe := [][]float64{{0.2, 1}, {0.9, 0}}
	e1, _ := neural.Estimate(probe)
	e2, _ := nback.Estimate(probe)
	if !slices.Equal(e1, e2) || neural.Trainings() != nback.Trainings() {
		t.Fatalf("neural-linear: estimates %v and %v, trainings %d and %d", e1, e2, neural.Trainings(), nback.Trainings())
	}

	iv, err := NewInterval(intervalCfg())
	if err != nil {
		t.Fatal(err)
	}
	intervalRounds(t, iv, 40, 1)
	buf.Reset()
	if err := iv.Write(&buf); err != nil {
		t.Fatal(err)
	}
	iback, err := ReadInterval(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := intervalRounds(t, iv, 40, 2), intervalRounds(t, iback, 40, 2); !slices.Equal(a, b) {
		t.Fatalf("interval: %v after a read, want %v", b, a)
	}
	if !slices.Equal(iv.Leaves(), iback.Leaves()) {
		t.Fatal("interval: the partitions differ")
	}
}

// edited writes v, applies change to its JSON object and returns the result.
func edited(t *testing.T, write func(*bytes.Buffer) error, change func(map[string]any)) string {
	t.Helper()
	var buf bytes.Buffer
	if err := write(&buf); err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(buf.Bytes(), &m); err != nil {
		t.Fatal(err)
	}
	change(m)
	out, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	return string(out)
}

func TestReadFeatureAndIntervalLearnersRejectsCorruptFiles(t *testing.T) {
	shared, _ := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: 0.4})
	featureRounds(t, shared, 5, 1)
	sw := func(b *bytes.Buffer) error { return shared.Write(b) }
	for name, change := range map[string]func(map[string]any){
		"version":  func(m map[string]any) { m["version"] = 2 },
		"unknown":  func(m map[string]any) { m["extra"] = 1 },
		"alpha":    func(m map[string]any) { m["alpha"] = -1 },
		"model":    func(m map[string]any) { m["model"] = map[string]any{"d": 0} },
		"not json": func(m map[string]any) { m["alpha"] = "x" },
	} {
		if _, err := ReadSharedLinUCB(strings.NewReader(edited(t, sw, change))); err == nil {
			t.Errorf("shared LinUCB, %s: read", name)
		}
	}

	neural, _ := NewNeuralLinear(neuralCfg())
	featureRounds(t, neural, 20, 1)
	nw := func(b *bytes.Buffer) error { return neural.Write(b) }
	other, _ := NewNeuralLinear(NeuralConfig{Dim: 2, Hidden: []int{5}, Seed: 1})
	var otherNet bytes.Buffer
	if err := other.Write(&otherNet); err != nil {
		t.Fatal(err)
	}
	var om map[string]any
	_ = json.Unmarshal(otherNet.Bytes(), &om)
	for name, change := range map[string]func(map[string]any){
		"version":   func(m map[string]any) { m["version"] = 2 },
		"unknown":   func(m map[string]any) { m["extra"] = 1 },
		"config":    func(m map[string]any) { m["config"].(map[string]any)["Dim"] = 0 },
		"network":   func(m map[string]any) { m["network"] = "e30=" },
		"shape":     func(m map[string]any) { m["network"] = om["network"] },
		"optimizer": func(m map[string]any) { m["optimizer"] = "e30K" },
		"head":      func(m map[string]any) { m["head"] = map[string]any{"d": 0} },
		"head size": func(m map[string]any) { m["head"] = om["head"] },
		"data":      func(m map[string]any) { m["ys"] = []any{} },
		"features":  func(m map[string]any) { m["xs"].([]any)[0] = []any{1} },
		"since":     func(m map[string]any) { m["since"] = 99 },
		"scale":     func(m map[string]any) { m["scale"] = 0.5 },
		"random":    func(m map[string]any) { m["rng"] = "AQ==" },
	} {
		if _, err := ReadNeuralLinear(strings.NewReader(edited(t, nw, change))); err == nil {
			t.Errorf("neural-linear, %s: read", name)
		}
	}
	if _, err := ReadNeuralLinear(strings.NewReader("{")); err == nil {
		t.Error("neural-linear: a truncated file was read")
	}

	iv, _ := NewInterval(intervalCfg())
	intervalRounds(t, iv, 20, 1)
	iw := func(b *bytes.Buffer) error { return iv.Write(b) }
	leaf := func(m map[string]any, i int) map[string]any { return m["leaves"].([]any)[i].(map[string]any) }
	for name, change := range map[string]func(map[string]any){
		"version": func(m map[string]any) { m["version"] = 2 },
		"unknown": func(m map[string]any) { m["extra"] = 1 },
		"config":  func(m map[string]any) { m["config"].(map[string]any)["High"] = -1 },
		"no leaf": func(m map[string]any) { m["leaves"] = []any{} },
		"gap":     func(m map[string]any) { leaf(m, 1)["low"] = 0.01 },
		"depth":   func(m map[string]any) { leaf(m, 0)["depth"] = 9 },
		"samples": func(m map[string]any) { leaf(m, 0)["rs"] = []any{}; leaf(m, 0)["xs"] = []any{0.1} },
		"count":   func(m map[string]any) { m["t"] = 3 },
		"random":  func(m map[string]any) { m["rng"] = "AQ==" },
	} {
		if _, err := ReadInterval(strings.NewReader(edited(t, iw, change))); err == nil {
			t.Errorf("interval, %s: read", name)
		}
	}
	if _, err := ReadInterval(strings.NewReader(`{"version":1,"config":{"Low":0,"High":1},"leaves":[{"low":0,"high":1,"sum":1e999}],"rng":""}`)); err == nil {
		t.Error("interval: a sum that is not finite was read")
	}
}

// TestStoredFeatureAndIntervalFormatsV1 reads the stored files of format
// version 1 of the three learners and compares their next choices with the
// stored ones.
func TestStoredFeatureAndIntervalFormatsV1(t *testing.T) {
	build := map[string]func() (func(*bytes.Buffer) error, error){
		"shared-linucb": func() (func(*bytes.Buffer) error, error) {
			l, err := NewSharedLinUCB(SharedConfig{Dim: 2, Alpha: 0.4})
			if err != nil {
				return nil, err
			}
			featureRounds(t, l, 30, 1)
			return func(b *bytes.Buffer) error { return l.Write(b) }, nil
		},
		"neural-linear": func() (func(*bytes.Buffer) error, error) {
			l, err := NewNeuralLinear(neuralCfg())
			if err != nil {
				return nil, err
			}
			featureRounds(t, l, 50, 1)
			return func(b *bytes.Buffer) error { return l.Write(b) }, nil
		},
		"interval": func() (func(*bytes.Buffer) error, error) {
			b, err := NewInterval(intervalCfg())
			if err != nil {
				return nil, err
			}
			intervalRounds(t, b, 40, 1)
			return func(buf *bytes.Buffer) error { return b.Write(buf) }, nil
		},
	}
	for name, mk := range build {
		file := name + "-v1.json"
		if *formattest.Update {
			w, err := mk()
			if err != nil {
				t.Fatal(err)
			}
			var buf bytes.Buffer
			if err := w(&buf); err != nil {
				t.Fatal(err)
			}
			formattest.Write(t, file, buf.Bytes())
		}
		data := bytes.NewReader(formattest.Read(t, file))
		var next []float64
		switch name {
		case "shared-linucb":
			l, err := ReadSharedLinUCB(data)
			if err != nil {
				t.Fatalf("%s: a stored file of version 1 no longer reads: %v", name, err)
			}
			for _, a := range featureRounds(t, l, 20, 2) {
				next = append(next, float64(a))
			}
		case "neural-linear":
			l, err := ReadNeuralLinear(data)
			if err != nil {
				t.Fatalf("%s: a stored file of version 1 no longer reads: %v", name, err)
			}
			for _, a := range featureRounds(t, l, 20, 2) {
				next = append(next, float64(a))
			}
		default:
			b, err := ReadInterval(data)
			if err != nil {
				t.Fatalf("%s: a stored file of version 1 no longer reads: %v", name, err)
			}
			next = intervalRounds(t, b, 20, 2)
		}
		formattest.Values(t, name+"-v1.values.json", next, 1e-9)
	}
}
