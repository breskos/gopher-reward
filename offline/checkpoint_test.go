package offline

import (
	"bytes"
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/internal/formattest"
	"github.com/breskos/gopher-reward/space"
	"github.com/breskos/gopher-reward/transition"
)

// boxLog is smallLog with actions in [−1, 1].
func boxLog() []transition.Transition {
	out := smallLog(1, 1)
	for i := range out {
		out[i].Action = []float64{float64(i%5)/2 - 1}
	}
	return out
}

// learner is one offline learner under test: run trains it with the given
// checkpoint settings, from a checkpoint when from is not nil, and returns its
// networks.
type learner struct {
	kind string
	run  func(every int, sink func(*Checkpoint) error, from *Checkpoint) ([]*nn.Network, error)
}

func offlineLearners() []learner {
	ctx := context.Background()
	disc, _ := space.NewDiscrete(2)
	box, _ := space.NewBox([]float64{-1}, []float64{1})
	data, cont := smallLog(1, 1), boxLog()
	const total = 60
	bc := func(as space.Space, data []transition.Transition) func(int, func(*Checkpoint) error, *Checkpoint) ([]*nn.Network, error) {
		return func(every int, sink func(*Checkpoint) error, from *Checkpoint) ([]*nn.Network, error) {
			cfg := BCConfig{Hidden: []int{4}, TotalSteps: total, BatchSize: 8, Seed: 3, CheckpointEvery: every, OnCheckpoint: sink}
			var c *Cloned
			var err error
			if from == nil {
				c, err = BehaviourCloning(ctx, data, as, cfg)
			} else {
				c, err = ResumeBehaviourCloning(ctx, data, as, cfg, from)
			}
			if err != nil {
				return nil, err
			}
			return []*nn.Network{c.Net}, nil
		}
	}
	discrete := func(alg string) func(int, func(*Checkpoint) error, *Checkpoint) ([]*nn.Network, error) {
		return func(every int, sink func(*Checkpoint) error, from *Checkpoint) ([]*nn.Network, error) {
			cfg := DiscreteConfig{Algorithm: alg, Hidden: []int{4}, TotalSteps: total, BatchSize: 8, TargetEvery: 7, Seed: 4, CheckpointEvery: every, OnCheckpoint: sink}
			var r *DiscreteResult
			var err error
			if from == nil {
				r, err = TrainDiscrete(ctx, data, 2, cfg)
			} else {
				r, err = ResumeDiscrete(ctx, data, 2, cfg, from)
			}
			if err != nil {
				return nil, err
			}
			return []*nn.Network{r.Q}, nil
		}
	}
	marwil := func(as space.Space, data []transition.Transition) func(int, func(*Checkpoint) error, *Checkpoint) ([]*nn.Network, error) {
		return func(every int, sink func(*Checkpoint) error, from *Checkpoint) ([]*nn.Network, error) {
			cfg := MARWILConfig{Hidden: []int{4}, TotalSteps: total, BatchSize: 8, Seed: 5, CheckpointEvery: every, OnCheckpoint: sink}
			var c *Cloned
			var err error
			if from == nil {
				c, err = MARWIL(ctx, data, as, cfg)
			} else {
				c, err = ResumeMARWIL(ctx, data, as, cfg, from)
			}
			if err != nil {
				return nil, err
			}
			return []*nn.Network{c.Net}, nil
		}
	}
	return []learner{
		{"bc-discrete", bc(disc, data)},
		{"bc-box", bc(box, cont)},
		{"cql", discrete(CQL)},
		{"iql", discrete(IQL)},
		{"bcq", discrete(BCQ)},
		{"iql-continuous", func(every int, sink func(*Checkpoint) error, from *Checkpoint) ([]*nn.Network, error) {
			cfg := ContinuousConfig{Hidden: []int{4}, TotalSteps: total, BatchSize: 8, Seed: 6, CheckpointEvery: every, OnCheckpoint: sink}
			var r *ContinuousResult
			var err error
			if from == nil {
				r, err = TrainContinuousIQL(ctx, cont, box, cfg)
			} else {
				r, err = ResumeContinuousIQL(ctx, cont, box, cfg, from)
			}
			if err != nil {
				return nil, err
			}
			return []*nn.Network{r.Actor}, nil
		}},
		{"marwil-discrete", marwil(disc, data)},
		{"marwil-box", marwil(box, cont)},
	}
}

// requireSameNetworks compares the parameters of two lists of networks bit for bit.
func requireSameNetworks(t *testing.T, name string, want, got []*nn.Network) {
	t.Helper()
	for i := range want {
		for l, layer := range want[i].Layers {
			g := got[i].Layers[l]
			for j := range layer.Weights {
				if math.Float64bits(layer.Weights[j]) != math.Float64bits(g.Weights[j]) {
					t.Fatalf("%s: network %d layer %d weight %d is %v, want %v", name, i, l, j, g.Weights[j], layer.Weights[j])
				}
			}
			for j := range layer.Biases {
				if math.Float64bits(layer.Biases[j]) != math.Float64bits(g.Biases[j]) {
					t.Fatalf("%s: network %d layer %d bias %d differs", name, i, l, j)
				}
			}
		}
	}
}

// Every offline learner resumed from any of its checkpoints, after a write and
// a read, ends with the same networks as the uninterrupted run, bit for bit.
func TestOfflineResumeMatchesUninterruptedRun(t *testing.T) {
	for _, l := range offlineLearners() {
		var cps []*Checkpoint
		full, err := l.run(20, func(c *Checkpoint) error {
			var buf bytes.Buffer
			if err := c.Write(&buf); err != nil {
				return err
			}
			back, err := ReadCheckpoint(&buf)
			if err != nil {
				return err
			}
			cps = append(cps, back)
			return nil
		}, nil)
		if err != nil {
			t.Fatalf("%s: %v", l.kind, err)
		}
		if len(cps) != 3 || cps[0].Kind != l.kind {
			t.Fatalf("%s: %d checkpoints of kind %q", l.kind, len(cps), cps[0].Kind)
		}
		for _, cp := range cps {
			got, err := l.run(0, nil, cp)
			if err != nil {
				t.Fatalf("%s: resume after %d steps: %v", l.kind, cp.Steps, err)
			}
			requireSameNetworks(t, l.kind, full, got)
		}
		plain, err := l.run(0, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		requireSameNetworks(t, l.kind+" without checkpoints", full, plain)
	}
}

func TestOfflineCheckpointErrors(t *testing.T) {
	ls := offlineLearners()
	stop := errors.New("stop")
	for _, l := range ls {
		if _, err := l.run(-1, nil, nil); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: a negative CheckpointEvery: %v", l.kind, err)
		}
		if _, err := l.run(5, nil, nil); !errors.Is(err, ErrConfig) {
			t.Errorf("%s: CheckpointEvery without OnCheckpoint: %v", l.kind, err)
		}
		if _, err := l.run(5, func(*Checkpoint) error { return stop }, nil); !errors.Is(err, stop) {
			t.Errorf("%s: the error of OnCheckpoint was not returned: %v", l.kind, err)
		}
	}
	// A checkpoint of CQL, changed one field at a time.
	var good *Checkpoint
	if _, err := ls[2].run(20, func(c *Checkpoint) error {
		if good == nil {
			good = c
		}
		return nil
	}, nil); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*Checkpoint){
		"another learner":   func(c *Checkpoint) { c.Kind = "iql" },
		"no steps":          func(c *Checkpoint) { c.Steps = 0 },
		"beyond the run":    func(c *Checkpoint) { c.Steps = 61 },
		"a missing network": func(c *Checkpoint) { c.Networks = c.Networks[:1] },
		"corrupt network":   func(c *Checkpoint) { c.Networks = [][]byte{[]byte("{"), c.Networks[1]} },
		"another shape": func(c *Checkpoint) {
			n, _ := nn.New(nn.Config{Inputs: 2, Hidden: []int{5}, Outputs: 2})
			var buf bytes.Buffer
			_ = persist.WriteNetwork(&buf, n)
			c.Networks = [][]byte{buf.Bytes(), c.Networks[1]}
		},
		"corrupt optimizer": func(c *Checkpoint) { c.Optimizers = [][]byte{[]byte("{")} },
		"corrupt source":    func(c *Checkpoint) { c.Rng = []byte{1} },
		"extra values":      func(c *Checkpoint) { c.Values = []value{1} },
	} {
		c := *good
		change(&c)
		if _, err := ls[2].run(0, nil, &c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := ResumeBehaviourCloning(context.Background(), nil, nil, BCConfig{}, nil); err == nil {
		t.Error("a resume of behaviour cloning without a checkpoint was accepted")
	}
	if _, err := ResumeDiscrete(context.Background(), nil, 2, DiscreteConfig{}, nil); err == nil {
		t.Error("a discrete resume without a checkpoint was accepted")
	}
	if _, err := ResumeContinuousIQL(context.Background(), nil, space.Box{}, ContinuousConfig{}, nil); err == nil {
		t.Error("a continuous resume without a checkpoint was accepted")
	}
	if _, err := ResumeMARWIL(context.Background(), nil, nil, MARWILConfig{}, nil); err == nil {
		t.Error("a MARWIL resume without a checkpoint was accepted")
	}

	var buf bytes.Buffer
	if err := good.Write(&buf); err != nil {
		t.Fatal(err)
	}
	text := buf.String()
	for name, in := range map[string]string{
		"not JSON":      "{",
		"version":       strings.Replace(text, `"version":1`, `"version":9`, 1),
		"unknown field": strings.Replace(text, `{"version"`, `{"extra":1,"version"`, 1),
		"no kind":       strings.Replace(text, `"kind":"cql"`, `"kind":""`, 1),
		"bad value":     strings.Replace(text, `"steps":20`, `"steps":20,"values":["x"]`, 1),
	} {
		if _, err := ReadCheckpoint(strings.NewReader(in)); err == nil {
			t.Errorf("%s: read", name)
		}
	}
}

// The running value of MARWIL is not set before its first batch; a checkpoint
// stores that as null and reads it back as NaN.
func TestValueStoresNaNAsNull(t *testing.T) {
	c := &Checkpoint{Kind: "x", Steps: 1, Values: []value{value(math.NaN()), 2}}
	var buf bytes.Buffer
	if err := c.Write(&buf); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(buf.String(), `"values":[null,2]`) {
		t.Fatalf("stored %s", buf.String())
	}
	back, err := ReadCheckpoint(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(float64(back.Values[0])) || back.Values[1] != 2 {
		t.Fatalf("values %v", back.Values)
	}
}

// TestStoredCheckpointFormatV1 reads the stored checkpoint of format version 1
// of every offline learner (see internal/formattest), resumes it to the end of
// the run and compares the outputs of the result's network on fixed inputs
// with the stored ones.
func TestStoredCheckpointFormatV1(t *testing.T) {
	for _, l := range offlineLearners() {
		name := "checkpoint-v1-" + l.kind
		if *formattest.Update {
			var stored []byte
			if _, err := l.run(20, func(c *Checkpoint) error {
				if stored == nil {
					var buf bytes.Buffer
					if err := c.Write(&buf); err != nil {
						return err
					}
					stored = buf.Bytes()
				}
				return nil
			}, nil); err != nil {
				t.Fatal(err)
			}
			formattest.Write(t, name+".json", stored)
		}
		cp, err := ReadCheckpoint(bytes.NewReader(formattest.Read(t, name+".json")))
		if err != nil {
			t.Fatalf("%s: a stored checkpoint of version 1 no longer reads: %v", l.kind, err)
		}
		nets, err := l.run(0, nil, cp)
		if err != nil {
			t.Fatalf("%s: the stored checkpoint does not resume: %v", l.kind, err)
		}
		out := formattest.Outputs(2, func(obs []float64) []float64 {
			y, err := nets[0].Predict(obs)
			if err != nil {
				t.Fatal(err)
			}
			return y
		})
		formattest.Values(t, name+".outputs.json", out, 1e-9)
	}
}
