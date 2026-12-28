package bandit

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/internal/linalg"
	"github.com/breskos/gopher-reward/internal/must"
)

// saveVersion is the version of the stored forms of SharedLinUCB,
// NeuralLinear, NeuralUCB and Interval.
const saveVersion = 1

// decodeStrict decodes one JSON value into v and refuses unknown fields.
func decodeStrict(r io.Reader, v any, what string) error {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("bandit: read %s: %w", what, err)
	}
	return nil
}

func checkSaveVersion(v int, what string) error {
	if v != saveVersion {
		return fmt.Errorf("bandit: %s version %d, this version reads %d", what, v, saveVersion)
	}
	return nil
}

// sharedState is the stored form of a SharedLinUCB.
type sharedState struct {
	Version int          `json:"version"`
	Alpha   float64      `json:"alpha"`
	Model   linalg.State `json:"model"`
}

// Write stores the learner as JSON; ReadSharedLinUCB reads it back, and the
// read learner makes the same choices as this one.
func (s *SharedLinUCB) Write(w io.Writer) error {
	return json.NewEncoder(w).Encode(sharedState{Version: saveVersion, Alpha: s.alpha, Model: s.model.State()})
}

// ReadSharedLinUCB reads a learner written by [SharedLinUCB.Write].
func ReadSharedLinUCB(r io.Reader) (*SharedLinUCB, error) {
	var st sharedState
	if err := decodeStrict(r, &st, "shared LinUCB"); err != nil {
		return nil, err
	}
	if err := checkSaveVersion(st.Version, "shared LinUCB"); err != nil {
		return nil, err
	}
	if err := validateNonNegative("alpha", st.Alpha); err != nil {
		return nil, err
	}
	m, err := linalg.RestoreRidge(st.Model)
	if err != nil {
		return nil, fmt.Errorf("bandit: read shared LinUCB: %w", err)
	}
	return &SharedLinUCB{model: m, alpha: st.Alpha}, nil
}

// neuralState is the stored form of a NeuralLinear.
type neuralState struct {
	Version int          `json:"version"`
	Config  NeuralConfig `json:"config"`
	Network []byte       `json:"network"`
	Opt     []byte       `json:"optimizer"`
	Head    linalg.State `json:"head"`
	Xs      [][]float64  `json:"xs"`
	Ys      []float64    `json:"ys"`
	Since   int          `json:"since"`
	Trained int          `json:"trained"`
	Scale   float64      `json:"scale"`
	Rng     []byte       `json:"rng"`
}

// Write stores the model as JSON: the configuration, the network with its
// optimizer state, the linear head, the rewards kept and the random source.
// ReadNeuralLinear reads it back, and the read model trains and chooses as
// this one would.
func (n *NeuralLinear) Write(w io.Writer) error {
	var net bytes.Buffer
	if err := persist.WriteNetwork(&net, n.net); err != nil {
		return fmt.Errorf("bandit: write network: %w", err)
	}
	opt, err := nn.MarshalOptimizer(n.step.Optimizer)
	if err != nil {
		return fmt.Errorf("bandit: write optimizer: %w", err)
	}
	rng, err := n.src.MarshalBinary() // a PCG always marshals
	must.OK(err)
	return json.NewEncoder(w).Encode(neuralState{
		Version: saveVersion, Config: n.cfg, Network: net.Bytes(), Opt: opt, Head: n.head.State(),
		Xs: n.xs, Ys: n.ys, Since: n.since, Trained: n.trained, Scale: n.scale, Rng: rng,
	})
}

// ReadNeuralLinear reads a model written by [NeuralLinear.Write].
func ReadNeuralLinear(r io.Reader) (*NeuralLinear, error) {
	var st neuralState
	if err := decodeStrict(r, &st, "neural-linear model"); err != nil {
		return nil, err
	}
	if err := checkSaveVersion(st.Version, "neural-linear model"); err != nil {
		return nil, err
	}
	n, err := NewNeuralLinear(st.Config)
	if err != nil {
		return nil, fmt.Errorf("bandit: read neural-linear model: %w", err)
	}
	net, err := persist.ReadNetwork(bytes.NewReader(st.Network))
	if err != nil {
		return nil, fmt.Errorf("bandit: read neural-linear network: %w", err)
	}
	if !sameLayers(net, n.net) {
		return nil, errors.New("bandit: the stored network does not have the shape of its configuration")
	}
	opt, err := nn.UnmarshalOptimizer(st.Opt)
	if err != nil {
		return nil, fmt.Errorf("bandit: read neural-linear optimizer: %w", err)
	}
	head, err := linalg.RestoreRidge(st.Head)
	if err != nil {
		return nil, fmt.Errorf("bandit: read neural-linear head: %w", err)
	}
	if head.Dim() != n.head.Dim() {
		return nil, fmt.Errorf("bandit: the stored head has %d features, the network gives %d", head.Dim(), n.head.Dim())
	}
	switch {
	case len(st.Xs) != len(st.Ys) || len(st.Xs) > st.Config.MaxData:
		return nil, fmt.Errorf("bandit: %d stored inputs and %d rewards, at most %d kept", len(st.Xs), len(st.Ys), st.Config.MaxData)
	case st.Since < 0 || st.Since >= n.cfg.TrainEvery || st.Trained < 0:
		return nil, fmt.Errorf("bandit: stored counters %d and %d out of range", st.Since, st.Trained)
	case !(st.Scale >= 1) || math.IsInf(st.Scale, 0):
		return nil, fmt.Errorf("bandit: stored reward scale %v, want at least 1", st.Scale)
	}
	if len(st.Xs) > 0 {
		if err := checkFeatures(st.Xs, n.cfg.Dim); err != nil {
			return nil, fmt.Errorf("bandit: stored inputs: %w", err)
		}
	}
	for _, y := range st.Ys {
		if err := checkReward(y); err != nil {
			return nil, fmt.Errorf("bandit: stored rewards: %w", err)
		}
	}
	if err := n.src.UnmarshalBinary(st.Rng); err != nil {
		return nil, fmt.Errorf("bandit: read neural-linear random source: %w", err)
	}
	n.net = net
	n.body = &nn.Network{Layers: net.Layers[:len(net.Layers)-1]}
	n.step.Optimizer = opt
	n.head = head
	n.xs, n.ys = st.Xs, st.Ys
	n.since, n.trained, n.scale = st.Since, st.Trained, st.Scale
	return n, nil
}

// sameLayers reports whether a and b have layers of the same sizes.
func sameLayers(a, b *nn.Network) bool {
	if len(a.Layers) != len(b.Layers) {
		return false
	}
	for i := range a.Layers {
		if len(a.Layers[i].Weights) != len(b.Layers[i].Weights) || len(a.Layers[i].Biases) != len(b.Layers[i].Biases) {
			return false
		}
	}
	return true
}

// intervalState is the stored form of an Interval bandit.
type intervalState struct {
	Version int            `json:"version"`
	Config  IntervalConfig `json:"config"`
	Leaves  []leafState    `json:"leaves"`
	T       int            `json:"t"`
	Rng     []byte         `json:"rng"`
}

type leafState struct {
	Low   float64   `json:"low"`
	High  float64   `json:"high"`
	Depth int       `json:"depth"`
	N     int       `json:"n"`
	Sum   float64   `json:"sum"`
	Xs    []float64 `json:"xs,omitempty"`
	Rs    []float64 `json:"rs,omitempty"`
}

// Write stores the bandit as JSON: the configuration, the partition with the
// statistics and samples of every leaf, and the random source. ReadInterval
// reads it back, and the read bandit chooses and splits as this one would.
func (b *Interval) Write(w io.Writer) error {
	st := intervalState{Version: saveVersion, Config: b.cfg, T: b.t}
	for _, l := range b.leaves {
		st.Leaves = append(st.Leaves, leafState{Low: l.low, High: l.high, Depth: l.depth, N: l.n, Sum: l.sum, Xs: l.xs, Rs: l.rs})
	}
	rng, err := b.src.MarshalBinary() // a PCG always marshals
	must.OK(err)
	st.Rng = rng
	return json.NewEncoder(w).Encode(st)
}

// ReadInterval reads a bandit written by [Interval.Write]. It checks that the
// leaves cover the interval in order.
func ReadInterval(r io.Reader) (*Interval, error) {
	var st intervalState
	if err := decodeStrict(r, &st, "interval bandit"); err != nil {
		return nil, err
	}
	if err := checkSaveVersion(st.Version, "interval bandit"); err != nil {
		return nil, err
	}
	b, err := NewInterval(st.Config)
	if err != nil {
		return nil, fmt.Errorf("bandit: read interval bandit: %w", err)
	}
	if len(st.Leaves) == 0 || st.Leaves[0].Low != b.cfg.Low || st.Leaves[len(st.Leaves)-1].High != b.cfg.High {
		return nil, errors.New("bandit: the stored leaves do not cover the interval of the configuration")
	}
	total := 0
	b.leaves = nil
	for i, l := range st.Leaves {
		switch {
		case !(l.Low < l.High) || (i > 0 && l.Low != st.Leaves[i-1].High):
			return nil, fmt.Errorf("bandit: stored leaf %d [%v, %v] does not follow the one before", i, l.Low, l.High)
		case l.Depth < 0 || l.Depth > b.cfg.MaxDepth || l.N < 0 || len(l.Xs) != len(l.Rs) || len(l.Xs) > l.N:
			return nil, fmt.Errorf("bandit: stored leaf %d has depth %d, %d rewards and %d samples", i, l.Depth, l.N, len(l.Xs))
		case math.IsNaN(l.Sum) || math.IsInf(l.Sum, 0):
			return nil, fmt.Errorf("bandit: stored leaf %d has a sum that is not finite", i)
		}
		total += l.N
		b.leaves = append(b.leaves, &leaf{low: l.Low, high: l.High, depth: l.Depth, n: l.N, sum: l.Sum, xs: l.Xs, rs: l.Rs})
	}
	if st.T != total {
		return nil, fmt.Errorf("bandit: %d stored rewards in all, the leaves hold %d", st.T, total)
	}
	if err := b.src.UnmarshalBinary(st.Rng); err != nil {
		return nil, fmt.Errorf("bandit: read interval random source: %w", err)
	}
	b.t = st.T
	return b, nil
}
