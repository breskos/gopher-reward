package usecase

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/space"
)

// Inventory is a single product with a stock between 0 and Max. In every period
// the seller orders up to MaxOrder units, which arrive at once; the stock is
// capped at Max, so units beyond Max are lost (and paid for). Demand is Poisson
// with mean Demand. A period costs OrderCost per unit ordered, HoldCost per unit
// left over, and ShortCost per unit of demand that cannot be met. The reward is
// the negative cost.
type Inventory struct {
	Max, MaxOrder       int
	Demand              float64
	OrderCost           float64
	HoldCost, ShortCost float64
	Gamma               float64
}

// DefaultInventory is the use case of gopher-reward-data: stock up to 20,
// orders up to 10, demand 3 per period, cost 2 per unit ordered, holding 1 and
// shortage 5, discount 0.95.
func DefaultInventory() Inventory {
	return Inventory{Max: 20, MaxOrder: 10, Demand: 3, OrderCost: 2, HoldCost: 1, ShortCost: 5, Gamma: 0.95}
}

// demandPMF returns the Poisson probabilities of 0 to n-1 demands, with the
// tail beyond n dropped: n is chosen so that the dropped mass is below 1e-15.
func (in Inventory) demandPMF() []float64 {
	n := int(in.Demand*4) + 40
	pmf := make([]float64, n)
	p := math.Exp(-in.Demand)
	for d := range n {
		if d > 0 {
			p *= in.Demand / float64(d)
		}
		pmf[d] = p
	}
	return pmf
}

// Model is the exact dynamics of the use case, for Solve and EvaluatePolicy.
func (in Inventory) Model() Model {
	pmf := in.demandPMF()
	return func(s, a int) (float64, []Outcome) {
		q := min(a, in.MaxOrder)
		stock := min(s+q, in.Max)
		reward := -in.OrderCost * float64(q)
		outs := make([]Outcome, 0, len(pmf))
		for d, p := range pmf {
			sold := min(d, stock)
			left := stock - sold
			unmet := d - sold
			reward -= p * (in.HoldCost*float64(left) + in.ShortCost*float64(unmet))
			outs = append(outs, Outcome{Next: left, Prob: p})
		}
		return reward, outs
	}
}

// Solve returns the optimal values of every stock level and an optimal order
// quantity for each.
func (in Inventory) Solve() ([]float64, []int, error) {
	return Solve(in.Max+1, in.MaxOrder+1, in.Model(), in.Gamma)
}

// BaseStock returns the policy that orders up to level S: it orders the
// difference between S and the stock, capped at MaxOrder.
func (in Inventory) BaseStock(level int) []int {
	pol := make([]int, in.Max+1)
	for s := range pol {
		pol[s] = min(max(level-s, 0), in.MaxOrder)
	}
	return pol
}

// InventoryEnv is the use case as an environment. The observation is the stock
// divided by Max; the action is the order quantity, 0 to MaxOrder. An episode is
// cut short after Horizon periods (a truncation, not a termination).
type InventoryEnv struct {
	in    Inventory
	rng   *rand.Rand
	stock int
	start int
}

// InventoryStart is the stock at the start of every episode. It is low on
// purpose: from a high stock the optimal first order is zero, which the best
// base-stock policy also gives, so the comparison would not tell them apart.
const InventoryStart = 2

// NewInventoryEnv returns the environment of in. Every episode starts at
// InventoryStart units in stock.
func NewInventoryEnv(in Inventory) (*InventoryEnv, error) {
	if in.Max < 1 || in.MaxOrder < 0 || in.Demand <= 0 || in.Gamma <= 0 || in.Gamma >= 1 {
		return nil, fmt.Errorf("usecase: invalid inventory %+v; Max must be at least 1, MaxOrder zero or more, Demand positive and Gamma in (0, 1)", in)
	}
	if InventoryStart > in.Max {
		return nil, fmt.Errorf("usecase: start stock %d above the maximum %d; raise Max to at least the start stock", InventoryStart, in.Max)
	}
	return &InventoryEnv{in: in, start: InventoryStart}, nil
}

// ObservationSpace is the stock fraction in [0, 1].
func (e *InventoryEnv) ObservationSpace() space.Space {
	b, _ := space.NewBox([]float64{0}, []float64{1})
	return b
}

// ActionSpace is the order quantity, 0 to MaxOrder.
func (e *InventoryEnv) ActionSpace() space.Space {
	d, _ := space.NewDiscrete(e.in.MaxOrder + 1)
	return d
}

// Reset starts an episode at the start stock. The demand of the episode is drawn from rng.
func (e *InventoryEnv) Reset(rng *rand.Rand) ([]float64, error) {
	if rng == nil {
		return nil, env.ErrNilRand
	}
	e.rng = rng
	e.stock = e.start
	return e.obs(), nil
}

// Step orders the quantity in action and sells the demand of the period.
func (e *InventoryEnv) Step(action []float64) (env.Step, error) {
	if e.rng == nil {
		return env.Step{}, env.ErrNotReset
	}
	if len(action) != 1 || action[0] != math.Trunc(action[0]) || action[0] < 0 || int(action[0]) > e.in.MaxOrder {
		return env.Step{}, fmt.Errorf("%w: order %v, want an integer in [0, %d]", env.ErrInvalidAction, action, e.in.MaxOrder)
	}
	q := int(action[0])
	stock := min(e.stock+q, e.in.Max)
	d := poisson(e.rng, e.in.Demand)
	sold := min(d, stock)
	e.stock = stock - sold
	cost := e.in.OrderCost*float64(q) + e.in.HoldCost*float64(e.stock) + e.in.ShortCost*float64(d-sold)
	return env.Step{Observation: e.obs(), Reward: -cost}, nil
}

func (e *InventoryEnv) obs() []float64 { return []float64{float64(e.stock) / float64(e.in.Max)} }

// poisson draws a Poisson variate by multiplying uniforms (Knuth), exact for the small means used here.
func poisson(rng *rand.Rand, mean float64) int {
	limit := math.Exp(-mean)
	k, p := 0, 1.0
	for {
		p *= rng.Float64()
		if p <= limit {
			return k
		}
		k++
	}
}
