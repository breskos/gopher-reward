package dqn

// Rainbow returns the configuration that combines the value-based improvements of
// this package: Double estimates, dueling networks, three-step returns, noisy
// networks, prioritized replay, and quantile return distributions with 51
// quantiles. The quantiles stand in for the categorical distribution of the Rainbow
// paper; see the variant notes in docs/dqn.md.
//
// Set TotalSteps and Seed (and Hidden, BufferSize, LearningRate as needed) on the
// result. The values here are the ones the Rainbow gate was run with; its result
// and the comparison with each single improvement are in the Rainbow section of
// docs/dqn.md.
func Rainbow() Config {
	return Config{
		Hidden:        []int{64, 64},
		Double:        true,
		Dueling:       true,
		NSteps:        3,
		Noisy:         true,
		NoisySigma:    0.5,
		Quantiles:     51,
		Prioritized:   true,
		PriorityAlpha: 0.6,
		PriorityBeta:  0.4,
		Tau:           0.01,
		LearningRate:  1e-3,
	}
}

// RainbowCategorical is Rainbow with the categorical distribution of the Rainbow
// paper (C51) in place of the quantiles: 51 atoms evenly spaced from vmin to
// vmax, which must bound the discounted returns of the task. Everything else is
// Rainbow's. The value function of a run is Result.Categorical.
//
// On cart-pole (vmin 0, vmax 100) its gate is in the Rainbow section of
// docs/dqn.md. The categorical distribution on its own, with one-step targets,
// learned cart-pole poorly on the development seeds: the values of most states
// lie close to the largest discounted return, where the clipped support piles
// the mass on the top atom.
func RainbowCategorical(vmin, vmax float64) Config {
	c := Rainbow()
	c.Quantiles, c.Atoms, c.VMin, c.VMax = 0, 51, vmin, vmax
	return c
}
