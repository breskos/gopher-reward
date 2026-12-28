package bandit

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/cfgerr"
	"github.com/breskos/gopher-reward/internal/linalg"
	"github.com/breskos/gopher-reward/internal/must"
)

// A decision with action features offers a set of candidate actions, each
// described by a feature vector of the same length: a price with the features
// of the customer, an offer with its category. features[a] is the vector of
// action a; the number of candidates may change from one decision to the next.
// The learners of this file keep one model of the reward of a feature vector,
// shared by all actions, so what is learned about one price carries over to
// its neighbours, which separate per-action models cannot do.
//
// For logging and off-policy evaluation, a decision with a fixed number of
// candidates is flattened into one context with [Flatten]; [Unflatten] gives
// the vectors back, and [FeaturePolicy] and [SharedRewardModel] adapt the
// learners to the estimators of package ope.

// FeatureLearner chooses among candidates described by feature vectors.
type FeatureLearner interface {
	// Act chooses one of the candidates.
	Act(features [][]float64) (Choice, error)
	// Update learns the reward of the candidate with the given features.
	Update(features []float64, reward float64) error
	// Probabilities returns the probability of every candidate.
	Probabilities(features [][]float64) ([]float64, error)
	// Estimate returns the predicted reward of every candidate.
	Estimate(features [][]float64) ([]float64, error)
}

// SharedConfig configures [SharedLinUCB].
type SharedConfig struct {
	// Dim is the length of every feature vector.
	Dim int
	// Lambda is the ridge penalty; zero takes DefaultLambda.
	Lambda float64
	// Alpha is the width of the confidence bound; zero makes the learner greedy.
	Alpha float64
}

// SharedLinUCB is LinUCB with one linear model θ for all actions: the bound of
// a candidate with features f is θᵀf + Alpha·√(fᵀA⁻¹f). The choice is
// deterministic; ties go to the first candidate.
type SharedLinUCB struct {
	model *linalg.Ridge
	alpha float64
}

// NewSharedLinUCB returns a shared linear model over feature vectors.
func NewSharedLinUCB(cfg SharedConfig) (*SharedLinUCB, error) {
	if cfg.Dim < 1 {
		return nil, cfgerr.Wrap(ErrConfig, fmt.Errorf("bandit: need at least one feature, got %d; set Dim to the length of an action's feature vector", cfg.Dim))
	}
	if err := validateNonNegative("alpha", cfg.Alpha); err != nil {
		return nil, err
	}
	lambda := cfg.Lambda
	if lambda == 0 {
		lambda = DefaultLambda
	}
	m, err := linalg.NewRidge(cfg.Dim, lambda)
	if err != nil {
		return nil, fmt.Errorf("bandit: %w", err)
	}
	return &SharedLinUCB{model: m, alpha: cfg.Alpha}, nil
}

// Coefficients returns a copy of θ.
func (s *SharedLinUCB) Coefficients() []float64 { return s.model.Theta() }

// Count returns the number of rewards learned.
func (s *SharedLinUCB) Count() int { return s.model.Count() }

func (s *SharedLinUCB) bounds(features [][]float64, alpha float64) ([]float64, error) {
	if err := checkFeatures(features, s.model.Dim()); err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	for a, f := range features {
		mean, err := s.model.Predict(f)
		must.OK(err)
		v := 0.0
		if alpha > 0 {
			v, err = s.model.Variance(f)
			must.OK(err)
		}
		out[a] = mean + alpha*math.Sqrt(math.Max(v, 0))
	}
	return out, nil
}

// Act chooses the candidate with the highest bound.
func (s *SharedLinUCB) Act(features [][]float64) (Choice, error) {
	b, err := s.bounds(features, s.alpha)
	if err != nil {
		return Choice{}, err
	}
	return Choice{Action: argmax(b), Probability: 1}, nil
}

// Probabilities is one for the candidate with the highest bound.
func (s *SharedLinUCB) Probabilities(features [][]float64) ([]float64, error) {
	b, err := s.bounds(features, s.alpha)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	out[argmax(b)] = 1
	return out, nil
}

// Estimate returns θᵀf for every candidate.
func (s *SharedLinUCB) Estimate(features [][]float64) ([]float64, error) {
	return s.bounds(features, 0)
}

// Update learns the reward of the candidate with features f.
func (s *SharedLinUCB) Update(f []float64, reward float64) error {
	if err := checkReward(reward); err != nil {
		return err
	}
	if err := s.model.Update(f, reward); err != nil {
		return fmt.Errorf("bandit: update: %w", err)
	}
	return nil
}

// NeuralConfig configures [NeuralLinear].
type NeuralConfig struct {
	// Dim is the length of every feature vector.
	Dim int
	// Hidden holds the hidden layers of the network, tanh; the last one is the
	// representation the linear head uses. Default {32, 16}.
	Hidden []int
	// Alpha is the width of the confidence bound of the linear head; zero
	// makes the choice greedy on the head's mean.
	Alpha float64
	// Lambda is the ridge penalty of the linear head; zero takes DefaultLambda.
	Lambda float64
	// TrainEvery is the number of rewards between two trainings of the network
	// on all rewards so far. Default 100.
	TrainEvery int
	// Epochs is the number of passes over the data at each training. Default 20.
	Epochs int
	// BatchSize and LearningRate drive the Adam steps. Default 32 and 3e-3.
	BatchSize    int
	LearningRate float64
	// MaxData bounds the rewards kept for training; the oldest are dropped.
	// Default 10,000.
	MaxData int
	// Seed drives the network's initialization and its minibatches.
	Seed uint64
}

func (c NeuralConfig) withDefaults() (NeuralConfig, error) {
	if c.Hidden == nil {
		c.Hidden = []int{32, 16}
	}
	def := func(v *int, d int) {
		if *v == 0 {
			*v = d
		}
	}
	def(&c.TrainEvery, 100)
	def(&c.Epochs, 20)
	def(&c.BatchSize, 32)
	def(&c.MaxData, 10_000)
	if c.LearningRate == 0 {
		c.LearningRate = 3e-3
	}
	if c.Lambda == 0 {
		c.Lambda = DefaultLambda
	}
	switch {
	case c.Dim < 1:
		return c, fmt.Errorf("bandit: need at least one feature, got %d; set Dim to the length of an action's feature vector", c.Dim)
	case len(c.Hidden) == 0:
		return c, errors.New("bandit: the neural model needs a hidden layer; its last layer is the representation of the linear head")
	case c.TrainEvery < 1 || c.Epochs < 1 || c.BatchSize < 1 || c.MaxData < 1:
		return c, errors.New("bandit: TrainEvery, Epochs, BatchSize and MaxData must be positive; 0 takes the defaults")
	case !(c.LearningRate > 0) || math.IsInf(c.LearningRate, 0):
		return c, fmt.Errorf("bandit: LearningRate %v must be positive and finite; 3e-3 is the default", c.LearningRate)
	}
	if err := validateNonNegative("alpha", c.Alpha); err != nil {
		return c, err
	}
	return c, nil
}

// NeuralLinear is a neural bandit in the neural-linear form: a network learns
// the reward of a feature vector, and a ridge model on the network's last
// hidden layer gives the mean and the confidence bound of each candidate.
// Every TrainEvery rewards the network is trained on all rewards kept, and the
// linear head is refitted on the new representation.
//
// [NeuralUCB] puts the confidence bound on the gradient of the network with
// respect to all its weights instead; this model takes it on the last layer
// only, the neural-linear form.
type NeuralLinear struct {
	cfg     NeuralConfig
	net     *nn.Network
	body    *nn.Network // net without its output layer
	head    *linalg.Ridge
	step    nn.Step
	src     *rand.PCG
	rng     *rand.Rand
	xs      [][]float64
	ys      []float64
	since   int
	trained int
	scale   float64 // the largest absolute reward, for the network's targets
}

// NewNeuralLinear returns a neural-linear model over feature vectors.
func NewNeuralLinear(cfg NeuralConfig) (*NeuralLinear, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	src := rand.NewPCG(cfg.Seed, 0x4e4c)
	rng := rand.New(src)
	net, err := nn.New(nn.Config{
		Inputs: cfg.Dim, Hidden: cfg.Hidden, Outputs: 1,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rng,
	})
	if err != nil {
		return nil, fmt.Errorf("bandit: %w", err)
	}
	n := &NeuralLinear{
		cfg: cfg, net: net, src: src, rng: rng, scale: 1,
		body: &nn.Network{Layers: net.Layers[:len(net.Layers)-1]},
		step: nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: cfg.LearningRate, Rand: rng},
	}
	n.head = n.newHead()
	return n, nil
}

func (n *NeuralLinear) newHead() *linalg.Ridge {
	h, err := linalg.NewRidge(n.body.OutputSize()+1, n.cfg.Lambda)
	must.OK(err)
	return h
}

// represent returns the network's last hidden layer for f, with a constant 1.
func (n *NeuralLinear) represent(f []float64) []float64 {
	z, err := n.body.Predict(f)
	must.OK(err)
	return append(z, 1)
}

// Trainings returns the number of trainings of the network so far.
func (n *NeuralLinear) Trainings() int { return n.trained }

func (n *NeuralLinear) bounds(features [][]float64, alpha float64) ([]float64, error) {
	if err := checkFeatures(features, n.cfg.Dim); err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	for a, f := range features {
		z := n.represent(f)
		mean, err := n.head.Predict(z)
		must.OK(err)
		v := 0.0
		if alpha > 0 {
			v, err = n.head.Variance(z)
			must.OK(err)
		}
		out[a] = mean + alpha*math.Sqrt(math.Max(v, 0))
	}
	return out, nil
}

// Act chooses the candidate with the highest bound.
func (n *NeuralLinear) Act(features [][]float64) (Choice, error) {
	b, err := n.bounds(features, n.cfg.Alpha)
	if err != nil {
		return Choice{}, err
	}
	return Choice{Action: argmax(b), Probability: 1}, nil
}

// Probabilities is one for the candidate with the highest bound.
func (n *NeuralLinear) Probabilities(features [][]float64) ([]float64, error) {
	b, err := n.bounds(features, n.cfg.Alpha)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(features))
	out[argmax(b)] = 1
	return out, nil
}

// Estimate returns the head's mean for every candidate.
func (n *NeuralLinear) Estimate(features [][]float64) ([]float64, error) {
	return n.bounds(features, 0)
}

// Update learns the reward of the candidate with features f; every TrainEvery
// rewards it trains the network and refits the head.
func (n *NeuralLinear) Update(f []float64, reward float64) error {
	if err := checkFeatures([][]float64{f}, n.cfg.Dim); err != nil {
		return err
	}
	if err := checkReward(reward); err != nil {
		return err
	}
	n.xs = append(n.xs, append([]float64(nil), f...))
	n.ys = append(n.ys, reward)
	if len(n.xs) > n.cfg.MaxData {
		n.xs, n.ys = n.xs[1:], n.ys[1:]
	}
	n.scale = math.Max(n.scale, math.Abs(reward))
	if err := n.head.Update(n.represent(f), reward); err != nil {
		return fmt.Errorf("bandit: update: %w", err)
	}
	n.since++
	if n.since >= n.cfg.TrainEvery {
		n.since = 0
		return n.train()
	}
	return nil
}

// train fits the network to the rewards kept, scaled by the largest absolute
// reward, and refits the head on the new representation.
func (n *NeuralLinear) train() error {
	if err := fitRewards(n.net, n.step, n.rng, n.cfg, n.xs, n.ys, n.scale); err != nil {
		return err
	}
	n.head = n.newHead()
	for i, x := range n.xs {
		must.OK(n.head.Update(n.represent(x), n.ys[i]))
	}
	n.trained++
	return nil
}

// fitRewards trains net for cfg.Epochs passes over the rewards ys of the
// inputs xs, divided by scale, in shuffled minibatches drawn with rng.
func fitRewards(net *nn.Network, step nn.Step, rng *rand.Rand, cfg NeuralConfig, xsAll [][]float64, ys []float64, scale float64) error {
	order := make([]int, len(xsAll))
	for i := range order {
		order[i] = i
	}
	for range cfg.Epochs {
		rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
		for start := 0; start < len(order); start += cfg.BatchSize {
			end := min(start+cfg.BatchSize, len(order))
			xs := make([][]float64, 0, end-start)
			ts := make([][]float64, 0, end-start)
			for _, i := range order[start:end] {
				xs = append(xs, xsAll[i])
				ts = append(ts, []float64{ys[i] / scale})
			}
			if _, err := net.TrainBatchWith(xs, ts, step); err != nil {
				return fmt.Errorf("bandit: train: %w", err)
			}
		}
	}
	return nil
}

func checkFeatures(features [][]float64, dim int) error {
	if len(features) == 0 {
		return errors.New("bandit: no candidates; give at least one feature vector")
	}
	for a, f := range features {
		if len(f) != dim {
			return fmt.Errorf("bandit: candidate %d has %d features, want %d", a, len(f), dim)
		}
		for _, v := range f {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return fmt.Errorf("bandit: candidate %d has a feature that is not finite: %v", a, f)
			}
		}
	}
	return nil
}

func checkReward(r float64) error {
	if math.IsNaN(r) || math.IsInf(r, 0) {
		return fmt.Errorf("bandit: reward %v is not finite", r)
	}
	return nil
}

// Flatten joins the feature vectors of a decision into one context, for a log
// of transitions with a fixed number of candidates.
func Flatten(features [][]float64) []float64 {
	var out []float64
	for _, f := range features {
		out = append(out, f...)
	}
	return out
}

// Unflatten splits a context made by Flatten into vectors of length dim.
func Unflatten(x []float64, dim int) ([][]float64, error) {
	if dim < 1 || len(x) == 0 || len(x)%dim != 0 {
		return nil, fmt.Errorf("bandit: a context of %d values does not split into feature vectors of %d", len(x), dim)
	}
	out := make([][]float64, len(x)/dim)
	for a := range out {
		out[a] = x[a*dim : (a+1)*dim]
	}
	return out, nil
}

// FeaturePolicy turns a learner over feature vectors into the target policy of
// the estimators of package ope, for contexts made by Flatten. A context that
// does not split, or that the learner rejects, gets no probabilities, which
// the estimators report as an error.
func FeaturePolicy(l FeatureLearner, dim int) func(x []float64) []float64 {
	return func(x []float64) []float64 {
		fs, err := Unflatten(x, dim)
		if err != nil {
			return nil
		}
		p, err := l.Probabilities(fs)
		if err != nil {
			return nil
		}
		return p
	}
}

// SharedRewardModel turns a learner over feature vectors into the reward model
// of the doubly robust estimator of package ope, for contexts made by Flatten:
// the reward of action a is the learner's estimate for its features. A context
// that does not split gets NaN, which the estimator rejects.
func SharedRewardModel(l FeatureLearner, dim int) func(x []float64, action int) float64 {
	return func(x []float64, action int) float64 {
		fs, err := Unflatten(x, dim)
		if err != nil || action < 0 || action >= len(fs) {
			return math.NaN()
		}
		e, err := l.Estimate(fs[action : action+1])
		if err != nil {
			return math.NaN()
		}
		return e[0]
	}
}
