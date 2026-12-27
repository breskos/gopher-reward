package pg

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/eval"
	"github.com/breskos/gopher-reward/rollout"
	"github.com/breskos/gopher-reward/space"
)

var testBlocks = []int{3, 2, 4}

// multiLossAt returns the loss of one step as a function of the logits z.
func multiLossAt(h *polHead, z []float64, beta float64) float64 {
	return h.multiGrad(0, z, make([]float64, len(z)), beta)
}

func TestMultiGradientMatchesFiniteDifferences(t *testing.T) {
	z := []float64{0.3, -0.2, 0.9, 0.1, -0.4, 0.5, -1.1, 0.2, 0.7}
	a := []float64{2, 0, 1}
	p := blockSoftmax(z, testBlocks, nil)
	lp := multiLogp(p, testBlocks, a)
	for _, c := range []struct {
		name     string
		m        Method
		old, adv float64
		beta     float64
	}{
		{"A2C", A2C, lp, 1.3, 0.01},
		{"PPO inside", PPO, lp + 0.05, -0.7, 0.02},
		{"PPO clipped high", PPO, lp - 1, 0.8, 0.01},
		{"PPO clipped low", PPO, lp + 1, -0.8, 0},
		{"TRPO", TRPO, lp, 0.5, 0.01},
	} {
		h := &polHead{steps: []rollout.Step{{Vector: a, LogProb: c.old}}, adv: []float64{c.adv}, method: c.m, eps: 0.2, blocks: testBlocks}
		got := make([]float64, len(z))
		h.multiGrad(0, z, got, c.beta)
		const step = 1e-6
		for i := range z {
			up := append([]float64(nil), z...)
			down := append([]float64(nil), z...)
			up[i] += step
			down[i] -= step
			want := (multiLossAt(h, up, c.beta) - multiLossAt(h, down, c.beta)) / (2 * step)
			if math.Abs(got[i]-want) > 1e-6*math.Max(1, math.Abs(want)) {
				t.Fatalf("%s: dz[%d] = %v, numeric %v", c.name, i, got[i], want)
			}
		}
	}
}

func TestMultiLogpEntropyAndKL(t *testing.T) {
	z := []float64{0.3, -0.2, 0.9, 0.1, -0.4, 0.5, -1.1, 0.2, 0.7}
	a := []float64{1, 1, 3}
	h := &polHead{steps: []rollout.Step{{Vector: a}}, adv: []float64{0}, blocks: testBlocks}
	p := blockSoftmax(z, testBlocks, nil)
	want := math.Log(softmax(z[0:3])[1]) + math.Log(softmax(z[3:5])[1]) + math.Log(softmax(z[5:9])[3])
	if got := h.logp(0, z); math.Abs(got-want) > 1e-12 {
		t.Errorf("logp %v, want %v", got, want)
	}
	wantH := entropy(softmax(z[0:3])) + entropy(softmax(z[3:5])) + entropy(softmax(z[5:9]))
	if got := h.entropy(0, z); math.Abs(got-wantH) > 1e-12 {
		t.Errorf("entropy %v, want %v", got, wantH)
	}
	for _, k := range p {
		if !(k > 0 && k < 1) {
			t.Fatalf("block probabilities %v", p)
		}
	}
	if kl := h.klAt(0, z, z, nil); math.Abs(kl) > 1e-12 {
		t.Errorf("KL of a policy with itself %v", kl)
	}
	// The KL gradient matches finite differences in the new logits.
	z2 := []float64{0.1, 0.2, 0.3, -0.5, 0.4, 0.2, 0.1, -0.3, 0.6}
	dz := make([]float64, len(z2))
	h.klAt(0, z, z2, dz)
	const step = 1e-6
	for i := range z2 {
		up := append([]float64(nil), z2...)
		down := append([]float64(nil), z2...)
		up[i] += step
		down[i] -= step
		want := (h.klAt(0, z, up, nil) - h.klAt(0, z, down, nil)) / (2 * step)
		if math.Abs(dz[i]-want) > 1e-6 {
			t.Fatalf("KL gradient %d: %v, numeric %v", i, dz[i], want)
		}
	}
	// A large logit does not overflow.
	big := blockSoftmax([]float64{800, 0, 0, 0, 0, 0, 0, 0, 0}, testBlocks, make([]float64, 2))
	if big[0] != 1 || math.IsNaN(big[1]) {
		t.Errorf("softmax of a large logit %v", big)
	}
}

func newTestDials(t *testing.T) *envs.Dials {
	t.Helper()
	d, err := envs.NewDials()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// TestMultiDiscreteLearnsTheDials trains each method on the dials, two dials
// of three settings whose targets are shown in the observation; the greedy
// policy should set both.
func TestMultiDiscreteLearnsTheDials(t *testing.T) {
	for _, m := range []Method{PPO, A2C, TRPO} {
		t.Run(m.String(), func(t *testing.T) {
			cfg := Config{Method: m, TotalSteps: 8000, Rollout: 200, Hidden: []int{32}, Epochs: 4, MiniBatch: 50, LearningRate: 3e-3, Seed: 1}
			res, err := Train(context.Background(), newTestDials(t), cfg)
			if err != nil {
				t.Fatal(err)
			}
			score, err := eval.Run(context.Background(), newTestDials(t), MultiGreedy(res.Actor, []int{3, 3}), eval.Config{Episodes: 20, Seed: 5})
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%v: greedy return %.2f of 10", m, score.MeanReturn)
			if score.MeanReturn < 9 {
				t.Errorf("%v: greedy return %.2f, want at least 9 of 10", m, score.MeanReturn)
			}
		})
	}
}

// turningDials is a multi-discrete test environment whose step needs no random
// source, so its state fits in a snapshot and a resumed run can match an
// uninterrupted one bit for bit.
type turningDials struct {
	offset, steps int
	ready         bool
}

func (d *turningDials) ObservationSpace() space.Space {
	b, _ := space.NewBox(make([]float64, 5), []float64{1, 1, 1, 1, 1})
	return b
}

func (d *turningDials) ActionSpace() space.Space {
	m, _ := space.NewMultiDiscrete(3, 2)
	return m
}

func (d *turningDials) obs() []float64 {
	o := make([]float64, 5)
	o[(d.offset+d.steps)%3] = 1
	o[3+(d.offset+d.steps)%2] = 1
	return o
}

func (d *turningDials) Reset(rng *rand.Rand) ([]float64, error) {
	d.offset, d.steps, d.ready = rng.IntN(6), 0, true
	return d.obs(), nil
}

func (d *turningDials) Step(a []float64) (env.Step, error) {
	if !d.ready {
		return env.Step{}, errors.New("turningDials: Step before Reset")
	}
	r := 0.0
	if int(a[0]) == (d.offset+d.steps)%3 {
		r += 0.5
	}
	if int(a[1]) == (d.offset+d.steps)%2 {
		r += 0.5
	}
	d.steps++
	done := d.steps >= 7
	d.ready = !done
	return env.Step{Observation: d.obs(), Reward: r, Truncated: done}, nil
}

func (d *turningDials) Snapshot() ([]byte, error) {
	return json.Marshal([]any{d.offset, d.steps, d.ready})
}

func (d *turningDials) Restore(b []byte) error {
	var s struct {
		v [3]any
	}
	if err := json.Unmarshal(b, &s.v); err != nil {
		return fmt.Errorf("turningDials: %w", err)
	}
	off, ok1 := s.v[0].(float64)
	steps, ok2 := s.v[1].(float64)
	ready, ok3 := s.v[2].(bool)
	if !ok1 || !ok2 || !ok3 {
		return errors.New("turningDials: bad state")
	}
	d.offset, d.steps, d.ready = int(off), int(steps), ready
	return nil
}

var turningInputs = [][]float64{{1, 0, 0, 1, 0}, {0, 1, 0, 0, 1}, {0, 0, 1, 1, 0}}

func TestMultiDiscreteResumeMatchesUninterruptedRun(t *testing.T) {
	for _, m := range []Method{PPO, A2C, TRPO} {
		t.Run(m.String(), func(t *testing.T) {
			cfg := smallConfig(m, 3)
			cfg.Rollout = 100 // not a multiple of the episode length, so checkpoints fall inside episodes
			full, cps := trainWithCheckpoints(t, &turningDials{}, cfg, 3)
			if len(cps) == 0 {
				t.Fatal("no checkpoints were taken")
			}
			for _, cp := range cps {
				if !cp.HasEnvState() {
					t.Fatal("the test environment has a snapshot")
				}
				got, err := Resume(context.Background(), &turningDials{}, cfg, roundTrip(t, cp))
				if err != nil {
					t.Fatalf("resume from update %d: %v", cp.Updates(), err)
				}
				requireSameRun(t, full, got, turningInputs)
			}
		})
	}
}

func TestMultiDiscreteRefusals(t *testing.T) {
	cfg := smallConfig(PPO, 4)
	cfg.ActionMask = func([]float64) []bool { return []bool{true, true, true} }
	if _, err := Train(context.Background(), &turningDials{}, cfg); err == nil || !strings.Contains(err.Error(), "multi-discrete") {
		t.Errorf("a mask of the wrong length for a multi-discrete space: %v", err)
	}
	cfg.ActionMask = func([]float64) []bool { return []bool{true, true, true, false, false} }
	if _, err := Train(context.Background(), &turningDials{}, cfg); err == nil || !strings.Contains(err.Error(), "dimension 1") {
		t.Errorf("a mask without an allowed choice in a dimension: %v", err)
	}
	// A checkpoint of a multi-discrete run does not resume on another space.
	_, cps := trainWithCheckpoints(t, &turningDials{}, smallConfig(PPO, 4), 3)
	cp := roundTrip(t, cps[0])
	if _, err := Resume(context.Background(), newTestDials(t), smallConfig(PPO, 4), cp); err == nil || !strings.Contains(err.Error(), "sizes") {
		t.Errorf("resume on other sizes: %v", err)
	}
	// The stored sizes are checked when the checkpoint is read.
	var buf bytes.Buffer
	if err := cp.Write(&buf); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string][2]string{
		"zero choices":   {`"sizes":[3,2]`, `"sizes":[3,0]`},
		"two kinds":      {`"actions":0`, `"actions":2`},
		"no action kind": {`"sizes":[3,2],`, ``},
	} {
		raw := strings.Replace(buf.String(), change[0], change[1], 1)
		if raw == buf.String() {
			t.Fatalf("%s: the stored form has no %s", name, change[0])
		}
		if _, err := ReadCheckpoint(strings.NewReader(raw)); err == nil {
			t.Errorf("%s: read", name)
		}
	}
}

func TestMultiGreedyDefendsAgainstBadInput(t *testing.T) {
	actor, err := newMultiActor(5, []int{3, 2}, []int{4}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	pol := MultiGreedy(actor, []int{3, 2})
	if got := pol([]float64{1}); len(got) != 2 || got[0] != 0 || got[1] != 0 {
		t.Errorf("wrong observation size: %v, want zeros", got)
	}
	if got := MultiGreedy(actor, []int{3, 3})(turningInputs[0]); got[0] != 0 || got[1] != 0 {
		t.Errorf("sizes larger than the output: %v, want zeros", got)
	}
	got := pol(turningInputs[0])
	y, _ := actor.Predict(turningInputs[0])
	if got[0] != float64(nn.ArgMax(y[0:3])) || got[1] != float64(nn.ArgMax(y[3:5])) {
		t.Errorf("greedy choices %v for logits %v", got, y)
	}
}
