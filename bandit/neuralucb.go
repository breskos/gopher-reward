package bandit

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/must"
)

// NeuralUCB is the neural bandit of Zhou, Li and Gu (2020): a network f(f; θ)
// learns the reward of a feature vector, and the bound of a candidate is
//
//	scale·f(x) + Alpha·scale·√(Σ_j g_j² / Z_j),
//
// where g = ∇θ f(x) is the gradient of the network's output with respect to
// all its weights and biases, and Z = Lambda + Σ g² sums the squared gradients
// of the candidates whose rewards were learned, each taken when its reward
// came. Z is the diagonal of the matrix Lambda·I + Σ g gᵀ of the paper; the full
// matrix has one row per weight, and the diagonal is the approximation its
// reference code uses for networks of this size. scale is the largest absolute
// reward at the last training, which the network's targets are divided by.
//
// The network is trained every TrainEvery rewards on all rewards kept, as in
// [NeuralLinear]; before its first training it is the random initialization,
// and the bound alone guides the choice. The paper's width factor 1/m is part
// of Alpha. The choice is deterministic; ties go to the first candidate.
type NeuralUCB struct {
	cfg     NeuralConfig
	net     *nn.Network
	step    nn.Step
	src     *rand.PCG
	rng     *rand.Rand
	z       []float64 // Lambda plus the squared gradients learned, per parameter
	g       []float64 // scratch for one gradient
	xs      [][]float64
	ys      []float64
	since   int
	trained int
	scale   float64 // the largest absolute reward so far
	fitted  float64 // the scale of the network's targets at its last training
}

// NewNeuralUCB returns a NeuralUCB model over feature vectors. Lambda is the
// starting value of Z; Alpha the width of the bound.
func NewNeuralUCB(cfg NeuralConfig) (*NeuralUCB, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	src := rand.NewPCG(cfg.Seed, 0x4e55)
	rng := rand.New(src)
	net, err := nn.New(nn.Config{
		Inputs: cfg.Dim, Hidden: cfg.Hidden, Outputs: 1,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rng,
	})
	if err != nil {
		return nil, fmt.Errorf("bandit: %w", err)
	}
	z := make([]float64, net.Params())
	for i := range z {
		z[i] = cfg.Lambda
	}
	return &NeuralUCB{
		cfg: cfg, net: net, src: src, rng: rng, z: z, g: make([]float64, len(z)),
		step:  nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, Rand: rng},
		scale: 1, fitted: 1,
	}, nil
}

// Trainings returns the number of trainings of the network so far.
func (n *NeuralUCB) Trainings() int { return n.trained }

// outputGradient is the gradient of the network's output itself.
func outputGradient(_ int, _, dz []float64) float64 {
	dz[0] = 1
	return 0
}

// gradient writes ∇θ f(x) into n.g.
func (n *NeuralUCB) gradient(x []float64) {
	g, err := n.net.ParameterGradient(x, outputGradient, n.g)
	must.OK(err) // the features are checked, the network is ours
	n.g = g
}

// Width returns √(Σ_j g_j² / Z_j) for the features f, the width of the bound
// before Alpha and the scale. It shrinks as rewards of similar candidates are
// learned.
func (n *NeuralUCB) Width(f []float64) (float64, error) {
	if err := checkFeatures([][]float64{f}, n.cfg.Dim); err != nil {
		return 0, err
	}
	return n.width(f), nil
}

func (n *NeuralUCB) width(f []float64) float64 {
	n.gradient(f)
	var s float64
	for j, g := range n.g {
		s += g * g / n.z[j]
	}
	return math.Sqrt(s)
}

func (n *NeuralUCB) bounds(features [][]float64, alpha float64) ([]float64, error) {
	if err := checkFeatures(features, n.cfg.Dim); err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	for a, f := range features {
		y, err := n.net.Predict(f)
		must.OK(err)
		out[a] = n.fitted * y[0]
		if alpha > 0 {
			out[a] += alpha * n.fitted * n.width(f)
		}
	}
	return out, nil
}

// Act chooses the candidate with the highest bound.
func (n *NeuralUCB) Act(features [][]float64) (Choice, error) {
	b, err := n.bounds(features, n.cfg.Alpha)
	if err != nil {
		return Choice{}, err
	}
	return Choice{Action: argmax(b), Probability: 1}, nil
}

// Probabilities is one for the candidate with the highest bound.
func (n *NeuralUCB) Probabilities(features [][]float64) ([]float64, error) {
	b, err := n.bounds(features, n.cfg.Alpha)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	out[argmax(b)] = 1
	return out, nil
}

// Estimate returns the network's prediction of every candidate's reward.
func (n *NeuralUCB) Estimate(features [][]float64) ([]float64, error) {
	return n.bounds(features, 0)
}

// Update learns the reward of the candidate with features f: its squared
// gradient joins Z, and every TrainEvery rewards the network is trained on all
// rewards kept.
func (n *NeuralUCB) Update(f []float64, reward float64) error {
	if err := checkFeatures([][]float64{f}, n.cfg.Dim); err != nil {
		return err
	}
	if err := checkReward(reward); err != nil {
		return err
	}
	n.gradient(f)
	for j, g := range n.g {
		n.z[j] += g * g
	}
	n.xs = append(n.xs, append([]float64(nil), f...))
	n.ys = append(n.ys, reward)
	if len(n.xs) > n.cfg.MaxData {
		n.xs, n.ys = n.xs[1:], n.ys[1:]
	}
	n.scale = math.Max(n.scale, math.Abs(reward))
	n.since++
	if n.since < n.cfg.TrainEvery {
		return nil
	}
	n.since = 0
	if err := fitRewards(n.net, n.step, n.rng, n.cfg, n.xs, n.ys, n.scale); err != nil {
		return err
	}
	n.fitted = n.scale
	n.trained++
	return nil
}

// neuralUCBState is the stored form of a NeuralUCB.
type neuralUCBState struct {
	Version int          `json:"version"`
	Config  NeuralConfig `json:"config"`
	Network []byte       `json:"network"`
	Opt     []byte       `json:"optimizer"`
	Z       []float64    `json:"z"`
	Xs      [][]float64  `json:"xs"`
	Ys      []float64    `json:"ys"`
	Since   int          `json:"since"`
	Trained int          `json:"trained"`
	Scale   float64      `json:"scale"`
	Fitted  float64      `json:"fitted"`
	Rng     []byte       `json:"rng"`
}

// Write stores the model as JSON: the configuration, the network with its
// optimizer state, the sums Z, the rewards kept and the random source.
// ReadNeuralUCB reads it back, and the read model trains and chooses as this
// one would.
func (n *NeuralUCB) Write(w io.Writer) error {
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
	return json.NewEncoder(w).Encode(neuralUCBState{
		Version: saveVersion, Config: n.cfg, Network: net.Bytes(), Opt: opt, Z: n.z,
		Xs: n.xs, Ys: n.ys, Since: n.since, Trained: n.trained, Scale: n.scale, Fitted: n.fitted, Rng: rng,
	})
}

// ReadNeuralUCB reads a model written by [NeuralUCB.Write].
func ReadNeuralUCB(r io.Reader) (*NeuralUCB, error) {
	var st neuralUCBState
	if err := decodeStrict(r, &st, "NeuralUCB model"); err != nil {
		return nil, err
	}
	if err := checkSaveVersion(st.Version, "NeuralUCB model"); err != nil {
		return nil, err
	}
	n, err := NewNeuralUCB(st.Config)
	if err != nil {
		return nil, fmt.Errorf("bandit: read NeuralUCB model: %w", err)
	}
	net, err := persist.ReadNetwork(bytes.NewReader(st.Network))
	if err != nil {
		return nil, fmt.Errorf("bandit: read NeuralUCB network: %w", err)
	}
	if !sameLayers(net, n.net) {
		return nil, errors.New("bandit: the stored network does not have the shape of its configuration")
	}
	opt, err := nn.UnmarshalOptimizer(st.Opt)
	if err != nil {
		return nil, fmt.Errorf("bandit: read NeuralUCB optimizer: %w", err)
	}
	if len(st.Z) != len(n.z) {
		return nil, fmt.Errorf("bandit: %d stored sums Z, the network has %d parameters", len(st.Z), len(n.z))
	}
	for _, z := range st.Z {
		if !(z >= st.Config.Lambda) || math.IsInf(z, 0) {
			return nil, fmt.Errorf("bandit: stored sum Z %v, want a finite value of at least Lambda", z)
		}
	}
	switch {
	case len(st.Xs) != len(st.Ys) || len(st.Xs) > n.cfg.MaxData:
		return nil, fmt.Errorf("bandit: %d stored inputs and %d rewards, at most %d kept", len(st.Xs), len(st.Ys), n.cfg.MaxData)
	case st.Since < 0 || st.Since >= n.cfg.TrainEvery || st.Trained < 0:
		return nil, fmt.Errorf("bandit: stored counters %d and %d out of range", st.Since, st.Trained)
	case !(st.Scale >= 1) || math.IsInf(st.Scale, 0) || !(st.Fitted >= 1) || st.Fitted > st.Scale:
		return nil, fmt.Errorf("bandit: stored reward scales %v and %v, want 1 ≤ fitted ≤ scale", st.Fitted, st.Scale)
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
		return nil, fmt.Errorf("bandit: read NeuralUCB random source: %w", err)
	}
	n.net, n.step.Optimizer, n.z = net, opt, st.Z
	n.xs, n.ys = st.Xs, st.Ys
	n.since, n.trained, n.scale, n.fitted = st.Since, st.Trained, st.Scale, st.Fitted
	return n, nil
}
