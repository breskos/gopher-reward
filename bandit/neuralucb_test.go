package bandit

import (
	"bytes"
	"encoding/json"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

func ucbCfg() NeuralConfig {
	return NeuralConfig{Dim: 2, Hidden: []int{6, 4}, Alpha: 0.5, TrainEvery: 15, Epochs: 3, BatchSize: 8, MaxData: 40, Seed: 3}
}

func TestNeuralUCBChecks(t *testing.T) {
	for name, bad := range map[string]NeuralConfig{
		"dim":    {},
		"hidden": {Dim: 2, Hidden: []int{}},
		"alpha":  {Dim: 2, Alpha: -1},
		"layer":  {Dim: 2, Hidden: []int{0}},
	} {
		if _, err := NewNeuralUCB(bad); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	n, err := NewNeuralUCB(NeuralConfig{Dim: 2, TrainEvery: 5, MaxData: 8, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n.Act(nil); err == nil {
		t.Error("no candidates were accepted")
	}
	if _, err := n.Probabilities([][]float64{{1}}); err == nil {
		t.Error("a short vector was accepted")
	}
	if _, err := n.Width([]float64{1}); err == nil {
		t.Error("a short vector was accepted by Width")
	}
	if err := n.Update([]float64{1}, 1); err == nil {
		t.Error("a short vector was accepted by Update")
	}
	if err := n.Update([]float64{1, 1}, math.Inf(1)); err == nil {
		t.Error("an infinite reward was accepted")
	}
	for i := range 12 {
		if err := n.Update([]float64{float64(i), 1}, float64(i)); err != nil {
			t.Fatal(err)
		}
	}
	if n.Trainings() != 2 || len(n.xs) != 8 || n.fitted != 9 || n.scale != 11 {
		t.Fatalf("%d trainings, %d rewards kept, scales %v and %v", n.Trainings(), len(n.xs), n.fitted, n.scale)
	}
	// Both the mean and the width are in the units of the rewards the network
	// was last trained on.
	n.cfg.Alpha = 0.7
	x := []float64{3, 1}
	b, _ := n.bounds([][]float64{x}, n.cfg.Alpha)
	y, _ := n.net.Predict(x)
	w, _ := n.Width(x)
	if want := 9 * (y[0] + 0.7*w); math.Abs(b[0]-want) > 1e-12*math.Abs(want) {
		t.Fatalf("bound %v, want %v", b[0], want)
	}
	p, err := n.Probabilities([][]float64{{0, 1}, {11, 1}})
	if err != nil || p[0]+p[1] != 1 {
		t.Fatalf("probabilities %v, %v", p, err)
	}
	c, err := n.Act([][]float64{{0, 1}, {11, 1}})
	if err != nil || p[c.Action] != 1 || c.Probability != 1 {
		t.Fatalf("choice %+v, %v", c, err)
	}
}

// The width is √(Σ g²/Z) with g the gradient of the output with respect to
// every weight and bias, here taken by central differences on the network
// itself, and Z = Lambda plus the squared gradients of the rewards learned.
func TestNeuralUCBWidthIsTheGradientBound(t *testing.T) {
	n, err := NewNeuralUCB(NeuralConfig{Dim: 3, Hidden: []int{5, 4}, Lambda: 0.5, TrainEvery: 1000, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.3, -0.7, 0.4}
	numeric := func() []float64 {
		var g []float64
		out := func() float64 { y, _ := n.net.Predict(x); return y[0] }
		for _, l := range n.net.Layers {
			for _, p := range [][]float64{l.Weights, l.Biases} {
				for j := range p {
					v := p[j]
					p[j] = v + 1e-6
					up := out()
					p[j] = v - 1e-6
					down := out()
					p[j] = v
					g = append(g, (up-down)/2e-6)
				}
			}
		}
		return g
	}
	g := numeric()
	if len(g) != n.net.Params() {
		t.Fatalf("%d numeric gradients, %d parameters", len(g), n.net.Params())
	}
	width := func(z func(j int) float64) float64 {
		var s float64
		for j, v := range g {
			s += v * v / z(j)
		}
		return math.Sqrt(s)
	}
	got, err := n.Width(x)
	if err != nil {
		t.Fatal(err)
	}
	if want := width(func(int) float64 { return 0.5 }); math.Abs(got-want) > 1e-6*want {
		t.Fatalf("width %v before any reward, want %v", got, want)
	}
	if err := n.Update(x, 1); err != nil {
		t.Fatal(err)
	}
	got, _ = n.Width(x)
	if want := width(func(j int) float64 { return 0.5 + g[j]*g[j] }); math.Abs(got-want) > 1e-6*want {
		t.Fatalf("width %v after one reward, want %v", got, want)
	}
	// The bound before the first training is Alpha times the width above the
	// network's output.
	n.cfg.Alpha = 2
	b, err := n.bounds([][]float64{x}, n.cfg.Alpha)
	if err != nil {
		t.Fatal(err)
	}
	y, _ := n.net.Predict(x)
	if want := y[0] + 2*got; math.Abs(b[0]-want) > 1e-12 {
		t.Fatalf("bound %v, want %v", b[0], want)
	}
}

// Learning rewards of one candidate narrows its bound more than the bound of
// a candidate far from it.
func TestNeuralUCBWidthShrinksWhereRewardsAre(t *testing.T) {
	n, err := NewNeuralUCB(NeuralConfig{Dim: 2, Hidden: []int{8}, TrainEvery: 1000, Seed: 5})
	if err != nil {
		t.Fatal(err)
	}
	near, far := []float64{1, 0}, []float64{-1, 3}
	w0n, _ := n.Width(near)
	w0f, _ := n.Width(far)
	for range 50 {
		if err := n.Update(near, 0.5); err != nil {
			t.Fatal(err)
		}
	}
	w1n, _ := n.Width(near)
	w1f, _ := n.Width(far)
	if !(w1n/w0n < 0.3) || !(w1f/w0f > w1n/w0n) {
		t.Fatalf("widths near %v → %v, far %v → %v", w0n, w1n, w0f, w1f)
	}
}

func TestNeuralUCBLearnsTheBump(t *testing.T) {
	n, err := NewNeuralUCB(NeuralConfig{Dim: 3, Alpha: 0.1, Seed: 4})
	if err != nil {
		t.Fatal(err)
	}
	r, err := playBump(n, 4, 1500, 300)
	if err != nil {
		t.Fatal(err)
	}
	if r < 0.9 {
		t.Fatalf("NeuralUCB at %.3f of the oracle", r)
	}
}

func TestSavedNeuralUCBContinuesExactly(t *testing.T) {
	n, err := NewNeuralUCB(ucbCfg())
	if err != nil {
		t.Fatal(err)
	}
	featureRounds(t, n, 50, 1) // more than MaxData, three trainings and a partial count
	var buf bytes.Buffer
	if err := n.Write(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := ReadNeuralUCB(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if a, b := featureRounds(t, n, 40, 2), featureRounds(t, back, 40, 2); !slices.Equal(a, b) {
		t.Fatalf("%v after a read, want %v", b, a)
	}
	probe := [][]float64{{0.2, 1}, {0.9, 0}}
	e1, _ := n.Estimate(probe)
	e2, _ := back.Estimate(probe)
	if !slices.Equal(e1, e2) || !slices.Equal(n.z, back.z) || n.Trainings() != back.Trainings() {
		t.Fatalf("estimates %v and %v, trainings %d and %d", e1, e2, n.Trainings(), back.Trainings())
	}
}

func TestReadNeuralUCBRejectsDamage(t *testing.T) {
	n, _ := NewNeuralUCB(ucbCfg())
	featureRounds(t, n, 20, 1)
	w := func(b *bytes.Buffer) error { return n.Write(b) }
	other, _ := NewNeuralUCB(NeuralConfig{Dim: 2, Hidden: []int{5}, Seed: 1})
	var otherBuf bytes.Buffer
	if err := other.Write(&otherBuf); err != nil {
		t.Fatal(err)
	}
	var om map[string]any
	_ = json.Unmarshal(otherBuf.Bytes(), &om)
	for name, change := range map[string]func(map[string]any){
		"version":   func(m map[string]any) { m["version"] = 2 },
		"unknown":   func(m map[string]any) { m["extra"] = 1 },
		"config":    func(m map[string]any) { m["config"].(map[string]any)["Dim"] = 0 },
		"network":   func(m map[string]any) { m["network"] = "e30=" },
		"shape":     func(m map[string]any) { m["network"] = om["network"] },
		"optimizer": func(m map[string]any) { m["optimizer"] = "e30K" },
		"z size":    func(m map[string]any) { m["z"] = om["z"] },
		"z small":   func(m map[string]any) { m["z"].([]any)[0] = 0 },
		"data":      func(m map[string]any) { m["ys"] = []any{} },
		"features":  func(m map[string]any) { m["xs"].([]any)[0] = []any{1} },
		"rewards":   func(m map[string]any) { m["ys"].([]any)[0] = "x" },
		"since":     func(m map[string]any) { m["since"] = 99 },
		"scale":     func(m map[string]any) { m["scale"] = 0.5 },
		"fitted":    func(m map[string]any) { m["fitted"] = 1e9 },
		"random":    func(m map[string]any) { m["rng"] = "AQ==" },
	} {
		if _, err := ReadNeuralUCB(strings.NewReader(edited(t, w, change))); err == nil {
			t.Errorf("%s: read", name)
		}
	}
	if _, err := ReadNeuralUCB(strings.NewReader("{")); err == nil {
		t.Error("a truncated file was read")
	}
}

// TestStoredNeuralUCBFormatV1 reads the stored file of format version 1 and
// compares the next choices with the stored ones.
func TestStoredNeuralUCBFormatV1(t *testing.T) {
	const file = "neural-ucb-v1.json"
	if *formattest.Update {
		n, err := NewNeuralUCB(ucbCfg())
		if err != nil {
			t.Fatal(err)
		}
		featureRounds(t, n, 50, 1)
		var buf bytes.Buffer
		if err := n.Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, file, buf.Bytes())
	}
	n, err := ReadNeuralUCB(bytes.NewReader(formattest.Read(t, file)))
	if err != nil {
		t.Fatalf("a stored file of version 1 no longer reads: %v", err)
	}
	var next []float64
	for _, a := range featureRounds(t, n, 20, 2) {
		next = append(next, float64(a))
	}
	formattest.Values(t, "neural-ucb-v1.values.json", next, 1e-9)
}
