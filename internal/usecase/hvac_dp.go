package usecase

import (
	"math"
)

// hvacGrid is the temperature grid of the dynamic program: from −5 °C to 35 °C in
// steps of 0.05 °C, and the heater powers 0, 0.05, …, 1.
const (
	hvacTempMin  = -5.0
	hvacTempStep = 0.05
	hvacTempN    = 801
	hvacPowerN   = 21
	hvacNoiseN   = 21
)

// HVACPlan is the optimal schedule of the room, computed by backward induction
// on a temperature grid with linear interpolation of the values and Gaussian
// quadrature over the noise. The only approximations are the grid and the
// quadrature; they are far below the precision of the simulations that check it.
type HVACPlan struct {
	h      HVAC
	values [][]float64 // values[hour][temperature index]
	power  [][]float64 // power[hour][temperature index]: the optimal heater power
}

// SolveHVAC computes the optimal plan for hours 0 to Horizon−1.
func SolveHVAC(h HVAC) HVACPlan {
	n := h.Horizon
	plan := HVACPlan{h: h, values: make([][]float64, n+1), power: make([][]float64, n)}
	plan.values[n] = make([]float64, hvacTempN)
	// Quadrature nodes of the standard normal, on a symmetric grid with weights from its density.
	nodes, weights := gaussNodes(hvacNoiseN)
	for hour := n - 1; hour >= 0; hour-- {
		next := plan.values[hour+1]
		cur := make([]float64, hvacTempN)
		pol := make([]float64, hvacTempN)
		out := Outdoor(float64(hour))
		for i := range hvacTempN {
			temp := hvacTempMin + float64(i)*hvacTempStep
			best, bestU := math.Inf(-1), 0.0
			for k := range hvacPowerN {
				u := float64(k) / float64(hvacPowerN-1)
				mean := temp + h.Leak*(out-temp) + h.Gain*u
				v := 0.0
				for j, z := range nodes {
					t2 := mean + h.Noise*z
					r := -(h.EnergyCost*u + (t2-h.Comfort)*(t2-h.Comfort))
					v += weights[j] * (r + interp(next, t2))
				}
				if v > best {
					best, bestU = v, u
				}
			}
			cur[i], pol[i] = best, bestU
		}
		plan.values[hour] = cur
		plan.power[hour] = pol
	}
	return plan
}

// Power is the optimal heater power at an hour and a room temperature.
func (p HVACPlan) Power(hour int, temp float64) float64 {
	return interpPolicy(p.power[hour], temp)
}

// Value is the optimal undiscounted return from an hour and a room temperature.
func (p HVACPlan) Value(hour int, temp float64) float64 {
	return interp(p.values[hour], temp)
}

// interp linearly interpolates the values on the temperature grid, extending them
// constantly beyond the grid.
func interp(v []float64, temp float64) float64 {
	x := (temp - hvacTempMin) / hvacTempStep
	if x <= 0 {
		return v[0]
	}
	if x >= float64(len(v)-1) {
		return v[len(v)-1]
	}
	i := int(x)
	f := x - float64(i)
	return v[i]*(1-f) + v[i+1]*f
}

func interpPolicy(p []float64, temp float64) float64 {
	x := (temp - hvacTempMin) / hvacTempStep
	i := int(math.Round(math.Min(math.Max(x, 0), float64(len(p)-1))))
	return p[i]
}

// gaussNodes returns n nodes and normalized weights that approximate the
// standard normal by the midpoint rule on [−4, 4].
func gaussNodes(n int) ([]float64, []float64) {
	nodes := make([]float64, n)
	weights := make([]float64, n)
	total := 0.0
	for i := range n {
		z := -4 + 8*(float64(i)+0.5)/float64(n)
		nodes[i] = z
		weights[i] = math.Exp(-z * z / 2)
		total += weights[i]
	}
	for i := range weights {
		weights[i] /= total
	}
	return nodes, weights
}
