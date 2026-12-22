package pg

import (
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/rollout"
)

// optimize updates the policy and the critic on one rollout. It returns the
// mean entropy of the policy over the rollout before the update, the mean
// approximate KL divergence after it and the number of epochs it made.
func optimize(cfg Config, beta float64, buf *rollout.Buffer, adv rollout.Advantages,
	actor, critic *nn.Network, actorStep, criticStep nn.Step, rng *rand.Rand) (float64, float64, int, error) {
	steps := buf.Steps()
	n := len(steps)
	xs := make([][]float64, n)
	acts := make([]int, n)
	oldLogp := make([]float64, n)
	for i, s := range steps {
		xs[i] = s.Obs
		acts[i] = s.Action
		oldLogp[i] = s.LogProb
	}

	entropyMean := 0.0
	for _, x := range xs {
		p, err := actor.Predict(x)
		if err != nil {
			return 0, 0, 0, err
		}
		entropyMean += entropy(p)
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
				targets = append(targets, []float64{adv.Return[i]})
			}
			grad := func(k int, y, dz []float64) float64 {
				i := mbIdx[k]
				return policyGradient(cfg.Method, y, acts[i], adv.Advantage[i], oldLogp[i],
					cfg.ClipEpsilon, beta, dz)
			}
			if _, err := actor.TrainBatchGradient(mbXs, grad, actorStep); err != nil {
				return entropyMean, 0, epoch, err
			}
			if _, err := critic.TrainBatchWith(mbXs, targets, criticStep); err != nil {
				return entropyMean, 0, epoch, err
			}
		}
		epochs = epoch + 1
		if cfg.Method == PPO && cfg.TargetKL > 0 {
			kl, err := approxKL(actor, xs, acts, oldLogp)
			if err != nil {
				return entropyMean, 0, epochs, err
			}
			if kl > cfg.TargetKL {
				break
			}
		}
	}
	kl, err := approxKL(actor, xs, acts, oldLogp)
	return entropyMean, kl, epochs, err
}

// approxKL estimates the KL divergence between the old policy, whose
// log-probabilities of the actions are given, and the current one, with the
// mean of log π_old − log π over the sampled actions.
func approxKL(actor *nn.Network, xs [][]float64, acts []int, oldLogp []float64) (float64, error) {
	sum := 0.0
	for i, x := range xs {
		p, err := actor.Predict(x)
		if err != nil {
			return 0, err
		}
		sum += oldLogp[i] - logp(p, acts[i])
	}
	return sum / float64(len(xs)), nil
}
