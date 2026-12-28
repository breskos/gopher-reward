package sac

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-reward/internal/infer"
	"github.com/breskos/gopher-reward/internal/must"
	"github.com/breskos/gopher-reward/transition"
)

// The ensemble variants of the continuous SAC (see Config.Quantiles and
// Config.CrossQ).
//
// TQC (truncated quantile critics, Kuznetsov et al. 2020): every critic outputs
// Quantiles values, quantiles of its return distribution. The target pools the
// quantiles of all target critics, drops the largest Drop values of each critic,
// and uses the others as target atoms. A critic is trained by quantile regression
// (Huber) onto the atoms. The policy follows the mean of all quantiles of all
// critics.
//
// CrossQ (Bhatt et al. 2024): no target networks. The Bellman target comes from
// the critics themselves, evaluated before their update. The paper normalizes the
// critics with batch normalization; with Config.BatchNorm the critics here do too
// (see updateBatchNorm). Without it they use layer normalization, a deviation
// from the paper.

// ensemble holds the critics and the settings of the ensemble variants.
type ensemble struct {
	pred      *infer.Cache
	actor     *nn.Network
	critics   []*nn.Network
	targets   []*nn.Network // nil with CrossQ: the critics are their own targets
	steps     []nn.Step
	actorStep nn.Step
	center    []float64
	scale     []float64
	quantiles int // outputs of each critic; 1 for scalar critics
	drop      int // quantiles of each critic dropped from the pooled target
	tqc       bool
	subset    int           // REDQ: target critics per minimum; 0 without REDQ
	perm      []int         // REDQ: scratch for drawing the subset
	sub       []*nn.Network // REDQ: the drawn subset
	cfg       Config
	rng       *rand.Rand
}

// newEnsemble builds the critics, their targets and the optimizer steps.
func newEnsemble(cfg Config, pred *infer.Cache, actor *nn.Network, od, dim int,
	center, scale []float64, netRng, exploreRng *rand.Rand) *ensemble {
	m := max(cfg.Quantiles, 1)
	e := &ensemble{
		pred: pred, actor: actor, center: center, scale: scale,
		quantiles: m, drop: cfg.Drop, tqc: cfg.Quantiles > 0, cfg: cfg, rng: exploreRng,
		actorStep: newStep(cfg, netRng),
	}
	if cfg.REDQ {
		e.subset = cfg.Subset
		e.perm = make([]int, cfg.Critics)
		e.sub = make([]*nn.Network, cfg.Subset)
	}
	for range cfg.Critics {
		c, err := nn.New(nn.Config{
			Inputs: od + dim, Hidden: cfg.Hidden, Outputs: m,
			HiddenActivation: nn.ReLU, OutputActivation: nn.Linear,
			LayerNorm: cfg.CrossQ && cfg.BatchNorm == nil, BatchNorm: cfg.BatchNorm, Rand: netRng,
		})
		must.OK(err)
		e.critics = append(e.critics, c)
		e.steps = append(e.steps, newStep(cfg, netRng))
	}
	if !cfg.CrossQ {
		for _, c := range e.critics {
			e.targets = append(e.targets, c.Clone())
		}
	}
	return e
}

// newStep returns the optimizer step of one network.
func newStep(cfg Config, rng *rand.Rand) nn.Step {
	return nn.Step{Optimizer: nn.Adam(cfg.Beta1, 0.999, 1e-8), LearningRate: cfg.LearningRate, ClipNorm: cfg.MaxGradNorm, Rand: rng}
}

// update makes one gradient step on the critics and the actor for a batch and
// returns the temperature statistic, as update does.
func (e *ensemble) update(batch []transition.Transition, alpha float64) (updateStats, error) {
	if e.cfg.BatchNorm != nil {
		if err := e.updateBatchNorm(batch, alpha); err != nil {
			return updateStats{}, err
		}
		return e.updateActor(batch, alpha)
	}
	n := len(batch)
	dim := len(e.scale)
	N, M := len(e.critics), e.quantiles
	tgt := e.targets
	if tgt == nil {
		tgt = e.critics // CrossQ
	}
	atomsPer := 1 // target atoms of a sample
	if e.tqc {
		atomsPer = N * (M - e.drop)
	}
	a := make([]float64, dim)
	scratchU := make([]float64, dim)
	teps := make([]float64, dim)
	x := make([]float64, len(batch[0].NextState)+dim)
	pool := make([]float64, N*M)
	atoms := make([]float64, n*atomsPer)
	gamma := e.cfg.Gamma

	// Targets: the reward plus the discounted soft value of the next state, for
	// every target atom.
	for i, t := range batch {
		row := atoms[i*atomsPer : (i+1)*atomsPer]
		if t.Done {
			for j := range row {
				row[j] = t.Reward
			}
			continue
		}
		y, err := e.pred.Predict(e.actor, t.NextState)
		must.OK(err)
		normalInto(e.rng, teps)
		logp := squashInto(a, scratchU, y, teps, e.center, e.scale)
		copy(x, t.NextState)
		copy(x[len(t.NextState):], a)
		if e.tqc {
			for k, c := range tgt {
				out, err := e.pred.Predict(c, x)
				must.OK(err)
				copy(pool[k*M:(k+1)*M], out)
			}
			sort.Float64s(pool)
			for j := range row {
				row[j] = t.Reward + gamma*(pool[j]-alpha*logp)
			}
			continue
		}
		best := 0.0
		for k, c := range e.targetSubset(tgt) {
			out, err := e.pred.Predict(c, x)
			must.OK(err)
			if k == 0 || out[0] < best {
				best = out[0]
			}
		}
		row[0] = t.Reward + gamma*(best-alpha*logp)
	}

	// Critics: quantile regression (TQC) or the squared error (scalar critics).
	xs := make([][]float64, n)
	width := len(batch[0].State) + len(batch[0].Action)
	xsFlat := make([]float64, n*width)
	for i, t := range batch {
		xs[i] = xsFlat[i*width : (i+1)*width]
		copy(xs[i], t.State)
		copy(xs[i][len(t.State):], t.Action)
	}
	for k, c := range e.critics {
		grad := func(i int, y, dz []float64) float64 {
			row := atoms[i*atomsPer : (i+1)*atomsPer]
			if e.tqc {
				return quantileGrad(y, row, dz)
			}
			err := y[0] - row[0]
			dz[0] = err
			return 0.5 * err * err
		}
		if _, err := c.TrainBatchGradient(xs, grad, e.steps[k]); err != nil {
			return updateStats{}, fmt.Errorf("sac: critic: %w", err)
		}
	}

	return e.updateActor(batch, alpha)
}

// updateActor makes the gradient step of the actor. The policy follows the
// critics' value of the sampled action: TQC uses the mean over all quantiles of
// all critics, REDQ the mean of all critics, CrossQ the lowest critic. Critics
// with batch normalization are read with their running statistics.
func (e *ensemble) updateActor(batch []transition.Transition, alpha float64) (updateStats, error) {
	n := len(batch)
	dim := len(e.scale)
	N, M := len(e.critics), e.quantiles
	var stats updateStats
	a := make([]float64, dim)
	scratchU := make([]float64, dim)
	states := make([][]float64, n)
	eps := make([][]float64, n)
	epsFlat := make([]float64, n*dim)
	ys2 := make([][]float64, n)
	od := e.actor.OutputSize()
	ys2flat := make([]float64, n*od)
	ax := make([][]float64, n)
	sw := len(batch[0].State) + dim
	axFlat := make([]float64, n*sw)
	for i, t := range batch {
		states[i] = t.State
		ep := epsFlat[i*dim : (i+1)*dim]
		normalInto(e.rng, ep)
		y, err := e.pred.Predict(e.actor, t.State)
		must.OK(err)
		squashInto(a, scratchU, y, ep, e.center, e.scale)
		ys2[i] = ys2flat[i*od : (i+1)*od]
		copy(ys2[i], y)
		eps[i] = ep
		ax[i] = axFlat[i*sw : (i+1)*sw]
		copy(ax[i], t.State)
		copy(ax[i][len(t.State):], a)
	}
	grads := make([][][]float64, N)
	w := 1.0
	switch {
	case e.tqc:
		w = 1 / float64(N*M)
	case e.subset > 0:
		w = 1 / float64(N) // REDQ: the mean of all critics
	}
	for k, c := range e.critics {
		g, err := actionGradients(c, ax, dim, w)
		if err != nil {
			return updateStats{}, err
		}
		grads[k] = g
	}
	dq := make([][]float64, n)
	for i := range batch {
		if e.tqc || e.subset > 0 {
			sum := make([]float64, dim)
			for k := range e.critics {
				for j := range dim {
					sum[j] += grads[k][i][j]
				}
			}
			dq[i] = sum
			continue
		}
		best := 0
		bestQ := 0.0
		for k, c := range e.critics {
			out, err := e.pred.Predict(c, ax[i])
			must.OK(err)
			if k == 0 || out[0] < bestQ {
				best, bestQ = k, out[0]
			}
		}
		dq[i] = grads[best][i]
	}
	logps := make([]float64, n)
	actorGradFn := func(i int, y, dz []float64) float64 {
		actorGrad(y, eps[i], dq[i], e.scale, alpha, dz)
		return actorLoss(y, eps[i], dq[i], e.center, e.scale, alpha)
	}
	for i := range batch {
		logps[i] = squashInto(a, scratchU, ys2[i], eps[i], e.center, e.scale)
	}
	if _, err := e.actor.TrainBatchGradient(states, actorGradFn, e.actorStep); err != nil {
		return updateStats{}, fmt.Errorf("sac: actor: %w", err)
	}
	if e.cfg.Alpha == 0 {
		mean := 0.0
		for _, lp := range logps {
			mean += lp
		}
		mean /= float64(n)
		stats.dLogAlpha = -alpha * (mean + e.cfg.TargetEntropy)
	}
	return stats, nil
}

// updateBatchNorm makes the gradient step of CrossQ's critics with batch
// normalization. Every critic sees one batch of 2n rows: the pairs (s, a) of the
// sampled transitions, then the pairs (s', a') with a' drawn from the current
// policy. Before any critic changes, each critic's values of the (s', a') rows
// are taken with the statistics of that batch, as the training pass computes
// them; the target of row i is r + γ·(min over the critics − α·log π(a'|s')),
// or r for a terminal step. Each critic then trains on the squared error of its
// (s, a) rows; the (s', a') rows get no gradient of their own but count in the
// statistics. The gradient is doubled, because the network averages over 2n
// rows and the loss is the mean over n.
func (e *ensemble) updateBatchNorm(batch []transition.Transition, alpha float64) error {
	n := len(batch)
	dim := len(e.scale)
	sd := len(batch[0].State)
	width := sd + dim
	a := make([]float64, dim)
	scratchU := make([]float64, dim)
	eps := make([]float64, dim)
	flat := make([]float64, 2*n*width)
	xs := make([][]float64, 2*n)
	for i := range xs {
		xs[i] = flat[i*width : (i+1)*width]
	}
	logp := make([]float64, n)
	for i, t := range batch {
		copy(xs[i], t.State)
		copy(xs[i][sd:], t.Action)
		y, err := e.pred.Predict(e.actor, t.NextState)
		if err != nil {
			return fmt.Errorf("sac: actor: %w", err)
		}
		normalInto(e.rng, eps)
		logp[i] = squashInto(a, scratchU, y, eps, e.center, e.scale)
		copy(xs[n+i], t.NextState)
		copy(xs[n+i][sd:], a)
	}
	next := make([]float64, n) // the lowest critic value of (s', a')
	for k, c := range e.critics {
		_, _, err := c.BatchInputGradients(xs, func(ys, _ [][]float64) float64 {
			for i := range n {
				if v := ys[n+i][0]; k == 0 || v < next[i] {
					next[i] = v
				}
			}
			return 0
		}, nn.BatchStatistics)
		if err != nil {
			return fmt.Errorf("sac: critic: %w", err)
		}
	}
	target := make([]float64, n)
	for i, t := range batch {
		target[i] = t.Reward
		if !t.Done {
			target[i] += e.cfg.Gamma * (next[i] - alpha*logp[i])
		}
	}
	for k, c := range e.critics {
		_, err := c.TrainBatchGradients(xs, func(ys, dzs [][]float64) float64 {
			var loss float64
			for i := range n {
				d := ys[i][0] - target[i]
				dzs[i][0] = 2 * d
				loss += d * d
			}
			return loss
		}, e.steps[k])
		if err != nil {
			return fmt.Errorf("sac: critic: %w", err)
		}
	}
	return nil
}

// targetSubset returns the target critics whose minimum forms a target: all of
// them, or with REDQ a random subset of e.subset, drawn with e.rng.
func (e *ensemble) targetSubset(tgt []*nn.Network) []*nn.Network {
	if e.subset == 0 {
		return tgt
	}
	for i := range e.perm {
		e.perm[i] = i
	}
	for i := range e.sub {
		j := i + e.rng.IntN(len(e.perm)-i)
		e.perm[i], e.perm[j] = e.perm[j], e.perm[i]
		e.sub[i] = tgt[e.perm[i]]
	}
	return e.sub
}

// blend moves the targets towards the critics, when there are targets.
func (e *ensemble) blend() error {
	for k, t := range e.targets {
		if err := t.Blend(e.critics[k], e.cfg.Tau); err != nil {
			return err
		}
	}
	return nil
}

// quantileGrad is the quantile Huber loss of the critic's M quantiles y against
// the target atoms, and its gradient into dz. Quantile m has level (m+½)/M; its
// loss is |τ − 1{u<0}|·Huber(u) for u = atom − y, averaged over the atoms.
func quantileGrad(y, atoms, dz []float64) float64 {
	M, J := len(y), len(atoms)
	inv := 1 / float64(M*J)
	loss := 0.0
	for m := range M {
		tau := (float64(m) + 0.5) / float64(M)
		g := 0.0
		for _, z := range atoms {
			u := z - y[m]
			w := tau
			if u < 0 {
				w = 1 - tau
			}
			loss += w * huber(u)
			g += w * clipUnit(u)
		}
		dz[m] = -g * inv
	}
	return loss * inv
}

func huber(u float64) float64 {
	a := math.Abs(u)
	if a <= 1 {
		return 0.5 * u * u
	}
	return a - 0.5
}

func clipUnit(u float64) float64 {
	return max(-1, min(1, u))
}

// actionGradients returns, for every sample, the gradient with respect to the
// action part of the input of every output of c, weighted by w.
func actionGradients(c *nn.Network, xs [][]float64, dim int, w float64) ([][]float64, error) {
	grads, _, err := c.InputGradients(xs, func(_ int, _, dz []float64) float64 {
		for k := range dz {
			dz[k] = w
		}
		return 0
	})
	if err != nil {
		return nil, fmt.Errorf("sac: input gradients: %w", err)
	}
	out := make([][]float64, len(grads))
	for i, g := range grads {
		out[i] = g[len(g)-dim:]
	}
	return out, nil
}
