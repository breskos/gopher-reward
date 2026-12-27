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
