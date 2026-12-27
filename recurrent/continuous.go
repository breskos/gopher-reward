package recurrent

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// cstep is one decision of an episode with a continuous action.
type cstep struct {
	obs    []float64
	act    []float64 // the sampled action, before it is clipped to the box
	logp   float64   // log-density of act when it was taken
	reward float64
}

// trainBox runs the recurrent PPO with a Gaussian policy on a Box action space.
// The network outputs the mean of the action; the standard deviation is one
// learned value per action dimension, stored as its logarithm (state-independent,
// as in the usual PPO implementations). The clipped surrogate and GAE are those of
// the discrete case; the gradient with respect to the mean is the score
// (a − μ)/σ², and with respect to the log deviation (z² − 1), where z = (a − μ)/σ.
func trainBox(ctx context.Context, e env.Env, box space.Box, cfg Config, from *Checkpoint) (*Result, error) {
	low, high := box.Low(), box.High()
	dim := box.Dim()
	src := rand.NewPCG(cfg.Seed, 11)
	rng := rand.New(src)
	obs0, err := e.Reset(rng)
	if err != nil {
		return nil, fmt.Errorf("recurrent: reset: %w", err)
	}
	pol, err := newCell(cfg.Cell, len(obs0), cfg.Hidden, dim, rng)
	if err != nil {
		return nil, err
	}
	val, err := newCell(cfg.Cell, len(obs0), cfg.Hidden, 1, rng)
	if err != nil {
		return nil, err
	}
	polOpt := newAdam(pol, cfg.LearningRate)
	valOpt := newAdam(val, cfg.LearningRate)
	logStd := make([]float64, dim)
	stdOpt := newVecAdam(dim, cfg.LearningRate)

	res := &Result{Net: pol.(Policy), LogStd: logStd, Low: low, High: high}
	r := run{cell: cfg.Cell, pol: pol, val: val, polOpt: polOpt, valOpt: valOpt, logStd: logStd, stdOpt: stdOpt, src: src, res: res}
	if from != nil {
		if err := r.restore(from, cfg); err != nil {
			return nil, err
		}
	}
	for res.Steps < cfg.TotalSteps {
		if err := ctx.Err(); err != nil {
			return res, err
		}
		eps := make([][]cstep, 0, cfg.EpisodesPerUpdate)
		n := 0
		for range cfg.EpisodesPerUpdate {
			ep, err := rolloutBox(e, pol, logStd, low, high, rng)
			if err != nil {
				return res, err
			}
			ret := 0.0
			for _, s := range ep {
				ret += s.reward
			}
			res.Returns = append(res.Returns, ret)
			eps = append(eps, ep)
			n += len(ep)
		}
		res.Steps += n
		if err := updateBox(eps, n, pol, val, logStd, cfg, polOpt, valOpt, stdOpt, rng); err != nil {
			return res, err
		}
		if err := r.after(cfg, len(eps)); err != nil {
			return res, err
		}
	}
	return res, nil
}

// rolloutBox plays one episode with the stochastic Gaussian policy. The environment
// receives the action clipped to the box.
func rolloutBox(e env.Env, pol cell, logStd, low, high []float64, rng *rand.Rand) ([]cstep, error) {
	obs, err := e.Reset(rng)
	if err != nil {
		return nil, err
	}
	var ep []cstep
	s := pol.newState()
	for {
		mu, next, err := pol.step(s, obs)
		if err != nil {
			return nil, err
		}
		s = next
		act := make([]float64, len(mu))
		for j := range mu {
			act[j] = mu[j] + math.Exp(logStd[j])*rng.NormFloat64()
		}
		clipped := make([]float64, len(act))
		for j := range act {
			clipped[j] = math.Max(low[j], math.Min(high[j], act[j]))
		}
		st, err := e.Step(clipped)
		if err != nil {
			return nil, fmt.Errorf("recurrent: step: %w", err)
		}
		ep = append(ep, cstep{obs: obs, act: act, logp: gaussLogProb(act, mu, logStd), reward: st.Reward})
		if st.Done() {
			return ep, nil
		}
		obs = st.Observation
	}
}

// gaussLogProb is the log-density of a with the mean mu and the deviations exp(logStd).
func gaussLogProb(a, mu, logStd []float64) float64 {
	var lp float64
	for j := range a {
		z := (a[j] - mu[j]) * math.Exp(-logStd[j])
		lp += -0.5*z*z - logStd[j] - 0.5*math.Log(2*math.Pi)
	}
	return lp
}

// updateBox runs the PPO epochs on a batch of episodes with n steps in total.
func updateBox(eps [][]cstep, n int, pol, val cell, logStd []float64, cfg Config, polOpt, valOpt *adam, stdOpt *vecAdam, rng *rand.Rand) error {
	items := make([]batchItem, len(eps))
	var sum, sumSq float64
	for i, ep := range eps {
		xs := make([][]float64, len(ep))
		rewards := make([]float64, len(ep))
		for k, s := range ep {
			xs[k] = s.obs
			rewards[k] = s.reward
		}
		vt, err := val.forward(xs)
		if err != nil {
			return err
		}
		items[i] = gaeRewards(rewards, vt.Output, cfg.Gamma, cfg.Lambda)
		for _, a := range items[i].adv {
			sum += a
			sumSq += a * a
		}
	}
	mean := sum / float64(n)
	std := math.Sqrt(math.Max(sumSq/float64(n)-mean*mean, 1e-12))
	for i := range items {
		for k := range items[i].adv {
			items[i].adv[k] = (items[i].adv[k] - mean) / std
		}
	}

	order := make([]int, len(eps))
	for i := range order {
		order[i] = i
	}
	for range cfg.Epochs {
		rng.Shuffle(len(order), func(a, b int) { order[a], order[b] = order[b], order[a] })
		for start := 0; start < len(order); start += cfg.MiniBatch {
			end := min(start+cfg.MiniBatch, len(order))
			m := 0
			for _, i := range order[start:end] {
				m += len(eps[i])
			}
			polGrads := pol.newGrads()
			valGrads := val.newGrads()
			gLog := make([]float64, len(logStd))
			for _, i := range order[start:end] {
				if err := episodeGradsBox(eps[i], items[i], pol, val, logStd, cfg, m, polGrads, valGrads, gLog); err != nil {
					return err
				}
			}
			polOpt.step(polGrads, cfg.MaxGradNorm)
			valOpt.step(valGrads, cfg.MaxGradNorm)
			stdOpt.step(logStd, gLog, cfg.MaxGradNorm)
		}
	}
	return nil
}

// episodeGradsBox adds the gradients of one episode: the policy gradient with
// respect to the means (through the cell) and the log deviations (into gLog), and
// the value gradient. m is the number of steps in the minibatch.
func episodeGradsBox(ep []cstep, item batchItem, pol, val cell, logStd []float64, cfg Config, m int, polGrads, valGrads cell, gLog []float64) error {
	xs := make([][]float64, len(ep))
	for k, s := range ep {
		xs[k] = s.obs
	}
	pt, err := pol.forward(xs)
	if err != nil {
		return err
	}
	dMu := make([][]float64, len(ep))
	for k, s := range ep {
		mu := pt.Output[k]
		r := math.Exp(gaussLogProb(s.act, mu, logStd) - s.logp)
		adv := item.adv[k]
		active := !((adv >= 0 && r > 1+cfg.ClipEpsilon) || (adv < 0 && r < 1-cfg.ClipEpsilon))
		c := 0.0 // d(loss)/d(log-density) of the step
		if active {
			c = -adv * r
		}
		d := make([]float64, len(mu))
		for j := range mu {
			sigma := math.Exp(logStd[j])
			z := (s.act[j] - mu[j]) / sigma
			d[j] = c * z / sigma / float64(m)
			// The entropy of a Gaussian is Σ log σ + const; its bonus enters the loss as −β·H.
			gLog[j] += (c*(z*z-1) - cfg.EntropyCoef) / float64(m)
		}
		dMu[k] = d
	}
	if err := pt.Backward(dMu, polGrads); err != nil {
		return err
	}
	vt, err := val.forward(xs)
	if err != nil {
		return err
	}
	dVal := make([][]float64, len(ep))
	for k := range ep {
		dVal[k] = []float64{(vt.Output[k][0] - item.ret[k]) / float64(m)}
	}
	return vt.Backward(dVal, valGrads)
}

// gaeRewards is gae for any reward sequence, with the critic's values as in gae.
func gaeRewards(rewards []float64, values [][]float64, gamma, lambda float64) batchItem {
	T := len(rewards)
	adv := make([]float64, T)
	ret := make([]float64, T)
	last := 0.0
	for k := T - 1; k >= 0; k-- {
		next := 0.0
		if k+1 < T {
			next = values[k+1][0]
		}
		delta := rewards[k] + gamma*next - values[k][0]
		last = delta + gamma*lambda*last
		adv[k] = last
		ret[k] = last + values[k][0]
	}
	return batchItem{adv: adv, ret: ret}
}

// vecAdam is Adam for one vector of parameters, here the log deviations.
type vecAdam struct {
	lr   float64
	t    int
	m, v []float64
}

func newVecAdam(n int, lr float64) *vecAdam {
	return &vecAdam{lr: lr, m: make([]float64, n), v: make([]float64, n)}
}

// step applies one Adam update to p with gradients g, clipped to the norm maxNorm.
func (a *vecAdam) step(p, g []float64, maxNorm float64) {
	var sq float64
	for _, v := range g {
		sq += v * v
	}
	scale := 1.0
	if norm := math.Sqrt(sq); maxNorm > 0 && norm > maxNorm {
		scale = maxNorm / norm
	}
	a.t++
	c1 := 1 - math.Pow(adamB1, float64(a.t))
	c2 := 1 - math.Pow(adamB2, float64(a.t))
	for i := range p {
		gr := g[i] * scale
		a.m[i] = adamB1*a.m[i] + (1-adamB1)*gr
		a.v[i] = adamB2*a.v[i] + (1-adamB2)*gr*gr
		p[i] -= a.lr * (a.m[i] / c1) / (math.Sqrt(a.v[i]/c2) + adamEps)
	}
}

// evaluateBox plays episodes with the mean action of the policy, clipped to the box.
func evaluateBox(e env.Env, pol Policy, box space.Box, episodes int, rng *rand.Rand) (float64, error) {
	low, high := box.Low(), box.High()
	total := 0.0
	for range episodes {
		obs, err := e.Reset(rng)
		if err != nil {
			return 0, err
		}
		s := pol.NewState()
		for {
			mu, next, err := pol.Step(s, obs)
			if err != nil {
				return 0, err
			}
			s = next
			act := make([]float64, len(mu))
			for j := range mu {
				act[j] = math.Max(low[j], math.Min(high[j], mu[j]))
			}
			st, err := e.Step(act)
			if err != nil {
				return 0, err
			}
			total += st.Reward
			if st.Done() {
				break
			}
			obs = st.Observation
		}
	}
	return total / float64(episodes), nil
}
