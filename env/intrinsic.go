package env

// IntrinsicReporter is implemented by environments that report an intrinsic
// reward per step next to the reward, such as the exploration bonus of
// rnd.WrapIntrinsic. The reward of the step stays the task's own; a learner
// that knows the interface trains a value head of its own for the intrinsic
// reward (see pg.Config.Intrinsic).
type IntrinsicReporter interface {
	// LastIntrinsic returns the intrinsic reward of the last step; zero after a
	// reset.
	LastIntrinsic() float64
}
