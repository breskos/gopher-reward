package pg

import (
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/infer"
)

// optimize updates the policy and the critic on one rollout. It returns the
// mean entropy of the policy over the rollout before the update, the mean
// approximate KL divergence after it and the number of epochs it made.
func optimize(cfg Config, beta float64, h *polHead, returns []float64,
	actor, critic *nn.Network, actorStep, criticStep nn.Step, rng *rand.Rand) (float64, float64, int, error) {
	if cfg.Method == TRPO {
		return trpoUpdate(cfg, beta, h, returns, actor, critic, criticStep, rng)
	}
	n := len(h.steps)
	xs := make([][]float64, n)
	for i, s := range h.steps {
		xs[i] = s.Obs
	}

	entropyMean := 0.0
	pred := infer.NewCache()
	for i, x := range xs {
		y, err := pred.Predict(actor, x)
		if err != nil {
			return 0, 0, 0, err
		}
		entropyMean += h.entropy(i, y)
	}
	entropyMean /= float64(n)

	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	var (
		mbXs    [][]float64
		mbIdx   []int
		targets = make([][]float64, 0, cfg.MiniBatch)
		epochs  int
	)
	for epoch := 0; epoch < cfg.Epochs; epoch++ {
		rng.Shuffle(n, func(i, j int) { order[i], order[j] = order[j], order[i] })
		for start := 0; start < n; start += cfg.MiniBatch {
			end := min(start+cfg.MiniBatch, n)
			mbIdx = order[start:end]
			mbXs = mbXs[:0]
			targets = targets[:0]
			for _, i := range mbIdx {
				mbXs = append(mbXs, xs[i])
				targets = append(targets, []float64{returns[i]})
			}
			grad := func(k int, y, dz []float64) float64 {
				return h.grad(mbIdx[k], y, dz, beta)
			}
			var gs [][]float64 // the gradients of the noise parameters, one row per sample
			if h.sde != nil {
				gs = make([][]float64, len(mbIdx))
				for k := range gs {
					gs[k] = make([]float64, len(h.sde.logSigma))
				}
				grad = func(k int, y, dz []float64) float64 {
					return h.sdeGrad(mbIdx[k], y, dz, gs[k], beta)
				}
			}
			if _, err := actor.TrainBatchGradient(mbXs, grad, actorStep); err != nil {
				return entropyMean, 0, epoch, err
			}
			if h.sde != nil {
				h.sde.step(gs, cfg.LearningRate, cfg.MaxGradNorm)
			}
			if _, err := critic.TrainBatchWith(mbXs, targets, criticStep); err != nil {
				return entropyMean, 0, epoch, err
			}
		}
		epochs = epoch + 1
		if cfg.Method == PPO && cfg.TargetKL > 0 {
			kl, err := approxKL(actor, xs, h)
			if err != nil {
				return entropyMean, 0, epochs, err
			}
			if kl > cfg.TargetKL {
				break
			}
		}
	}
	kl, err := approxKL(actor, xs, h)
	return entropyMean, kl, epochs, err
}

// approxKL estimates the KL divergence between the old policy, whose
// log-probabilities of the actions are stored in the steps, and the current
// one, with the mean of log π_old − log π over the sampled actions.
func approxKL(actor *nn.Network, xs [][]float64, h *polHead) (float64, error) {
	sum := 0.0
	pred := infer.NewCache()
	for i, x := range xs {
		y, err := pred.Predict(actor, x)
		if err != nil {
			return 0, err
		}
		sum += h.steps[i].LogProb - h.logp(i, y)
	}
	return sum / float64(len(xs)), nil
}
