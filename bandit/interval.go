package bandit

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/internal/cfgerr"
)

// IntervalConfig configures a bandit over an interval of actions.
type IntervalConfig struct {
	// Low and High bound the actions, a price or a dose: Low < High.
	Low, High float64
	// Leaves is the number of equal intervals the partition starts with.
	// Default 1.
	Leaves int
	// SplitAfter is the number of rewards after which a leaf is split into two
	// halves. Default 32. A negative value never splits: the partition stays a
	// fixed grid of Leaves intervals.
	SplitAfter int
	// MaxDepth bounds the number of halvings of a leaf. Default 12.
	MaxDepth int
	// Alpha scales the confidence width of the upper bound. Default 1. Set it
	// to about the range of the rewards: with rewards between 0 and 10, a width
	// of 1 explores too little and can settle on a poor region.
	Alpha float64
	// Epsilon is the probability of drawing the action uniformly from the
	// whole interval instead of from the leaf with the highest bound. Default
	// 0. A positive value gives every action a positive density, which the
	// off-policy estimators need.
	Epsilon float64
	// Seed drives the draws of the actions.
	Seed uint64
}

func (c IntervalConfig) withDefaults() (IntervalConfig, error) {
	if c.Leaves == 0 {
		c.Leaves = 1
	}
	if c.SplitAfter == 0 {
		c.SplitAfter = 32
	}
	if c.MaxDepth == 0 {
		c.MaxDepth = 12
	}
	if c.Alpha == 0 {
		c.Alpha = 1
	}
	switch {
	case !(c.Low < c.High) || math.IsInf(c.Low, 0) || math.IsInf(c.High, 0):
		return c, fmt.Errorf("bandit: the interval [%v, %v] must be finite with Low < High", c.Low, c.High)
	case c.Leaves < 1 || c.MaxDepth < 0:
		return c, errors.New("bandit: Leaves must be positive and MaxDepth not negative; 0 takes the defaults 1 and 12")
	case !(c.Alpha > 0) || math.IsInf(c.Alpha, 0):
		return c, fmt.Errorf("bandit: Alpha %v must be positive and finite; 1 is the default", c.Alpha)
	case !(c.Epsilon >= 0 && c.Epsilon <= 1):
		return c, fmt.Errorf("bandit: Epsilon %v outside [0, 1]", c.Epsilon)
	}
	return c, nil
}

// leaf is one interval of the partition with its statistics and, until it is
// split, its samples.
type leaf struct {
	low, high float64
	depth     int
	n         int
	sum       float64
	xs, rs    []float64 // the samples, kept until the split hands them on
}

// Interval is a bandit over the actions of an interval with an adaptive
// partition: the interval is cut into leaves, each round plays a point drawn
// uniformly from the leaf with the highest upper confidence bound, and a leaf
// is cut into two halves once it has SplitAfter rewards. The samples of a leaf
// go to the half they fall in, so the halves start with what the leaf learned.
// Regions with high rewards are therefore cut finer than the others, which a
// fixed grid with the same number of intervals cannot do.
//
// The upper bound of a leaf is its mean reward plus Alpha·√(2 ln t / n) for t
// rewards in all and n in the leaf; a leaf without rewards is played first.
// Interval is not safe for concurrent use.
type Interval struct {
	cfg    IntervalConfig
	leaves []*leaf
	t      int
	src    *rand.PCG
	rng    *rand.Rand
}

// IntervalChoice is an action of an Interval bandit with what an off-policy
// estimator needs.
type IntervalChoice struct {
	// Action is the chosen point.
	Action float64
	// Probability is the probability with which the leaf of Action was chosen:
	// (1 − Epsilon) for the leaf with the highest bound plus Epsilon times the
	// leaf's share of the interval.
	Probability float64
	// Density is the density of Action under the policy: Probability divided by
	// the width of the leaf, since the point is uniform within its leaf.
	Density float64
	// Low and High bound the leaf of Action.
	Low, High float64
}

// NewInterval returns a bandit over [cfg.Low, cfg.High].
func NewInterval(cfg IntervalConfig) (*Interval, error) {
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, cfgerr.Wrap(ErrConfig, err)
	}
	src := rand.NewPCG(cfg.Seed, 0x1e4f)
	b := &Interval{cfg: cfg, src: src, rng: rand.New(src)}
	w := (cfg.High - cfg.Low) / float64(cfg.Leaves)
	for i := range cfg.Leaves {
		hi := cfg.Low + float64(i+1)*w
		if i == cfg.Leaves-1 {
			hi = cfg.High
		}
		b.leaves = append(b.leaves, &leaf{low: cfg.Low + float64(i)*w, high: hi})
	}
	return b, nil
}

// bound returns the upper confidence bound of l.
func (b *Interval) bound(l *leaf) float64 {
	if l.n == 0 {
		return math.Inf(1)
	}
	return l.sum/float64(l.n) + b.cfg.Alpha*math.Sqrt(2*math.Log(float64(max(b.t, 1)))/float64(l.n))
}

// best returns the leaf with the highest bound; ties go to the first.
func (b *Interval) best() *leaf {
	best, value := b.leaves[0], math.Inf(-1)
	for _, l := range b.leaves {
		if v := b.bound(l); v > value {
			best, value = l, v
		}
	}
	return best
}

// Act chooses an action.
func (b *Interval) Act() IntervalChoice {
	best := b.best()
	var x float64
	if b.cfg.Epsilon > 0 && b.rng.Float64() < b.cfg.Epsilon {
		x = b.cfg.Low + b.rng.Float64()*(b.cfg.High-b.cfg.Low)
	} else {
		x = best.low + b.rng.Float64()*(best.high-best.low)
	}
	l := b.leafOf(x)
	p := b.cfg.Epsilon * (l.high - l.low) / (b.cfg.High - b.cfg.Low)
	if l == best {
		p += 1 - b.cfg.Epsilon
	}
	return IntervalChoice{Action: x, Probability: p, Density: p / (l.high - l.low), Low: l.low, High: l.high}
}

// leafOf returns the leaf that holds x; x must be in the interval.
func (b *Interval) leafOf(x float64) *leaf {
	for _, l := range b.leaves {
		if x < l.high {
			return l
		}
	}
	return b.leaves[len(b.leaves)-1]
}

// Update learns the reward of action x and splits its leaf when it has
// SplitAfter rewards.
func (b *Interval) Update(x, reward float64) error {
	if !(x >= b.cfg.Low && x <= b.cfg.High) {
		return fmt.Errorf("bandit: action %v outside [%v, %v]", x, b.cfg.Low, b.cfg.High)
	}
	if math.IsNaN(reward) || math.IsInf(reward, 0) {
		return fmt.Errorf("bandit: reward %v is not finite", reward)
	}
	l := b.leafOf(x)
	l.n++
	l.sum += reward
	b.t++
	if b.cfg.SplitAfter < 0 || l.depth >= b.cfg.MaxDepth {
		return nil
	}
	l.xs = append(l.xs, x)
	l.rs = append(l.rs, reward)
	if l.n >= b.cfg.SplitAfter {
		b.split(l)
	}
	return nil
}

// split replaces l by its two halves and hands its samples on.
func (b *Interval) split(l *leaf) {
	mid := (l.low + l.high) / 2
	lo := &leaf{low: l.low, high: mid, depth: l.depth + 1}
	hi := &leaf{low: mid, high: l.high, depth: l.depth + 1}
	for i, x := range l.xs {
		c := hi
		if x < mid {
			c = lo
		}
		c.n++
		c.sum += l.rs[i]
		c.xs = append(c.xs, x)
		c.rs = append(c.rs, l.rs[i])
	}
	for i, m := range b.leaves {
		if m == l {
			b.leaves = append(b.leaves[:i], append([]*leaf{lo, hi}, b.leaves[i+1:]...)...)
			break
		}
	}
	// A half that already has enough samples is split again.
	for _, c := range []*leaf{lo, hi} {
		if c.n >= b.cfg.SplitAfter && c.depth < b.cfg.MaxDepth {
			b.split(c)
		}
	}
}

// Leaves returns the bounds of the leaves of the partition, in order.
func (b *Interval) Leaves() [][2]float64 {
	out := make([][2]float64, len(b.leaves))
	for i, l := range b.leaves {
		out[i] = [2]float64{l.low, l.high}
	}
	return out
}

// Best returns the midpoint of the leaf with the highest mean reward among the
// leaves with rewards, the action to play when exploring stops, and that mean.
// Without rewards it returns the midpoint of the interval and 0.
func (b *Interval) Best() (float64, float64) {
	x, best := (b.cfg.Low+b.cfg.High)/2, math.Inf(-1)
	for _, l := range b.leaves {
		if l.n == 0 {
			continue
		}
		if m := l.sum / float64(l.n); m > best {
			x, best = (l.low+l.high)/2, m
		}
	}
	if math.IsInf(best, -1) {
		return x, 0
	}
	return x, best
}
