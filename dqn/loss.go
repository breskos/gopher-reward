package dqn

import "math"

// tdTarget computes the target of one transition: the reward plus the
// discounted value of the next state. A terminated episode has no next value.
//
// With double set, the action of the next state is chosen by the online
// network (qNextOnline) and evaluated by the target network (qNextTarget),
// which removes the upward bias of taking the maximum of noisy estimates. Without
// it, the target network chooses and evaluates, as in the original DQN.
func tdTarget(reward float64, terminated bool, gamma float64, qNextOnline, qNextTarget []float64, double bool) float64 {
	if terminated {
		return reward
	}
	if double {
		return reward + gamma*qNextTarget[argmax(qNextOnline)]
	}
	return reward + gamma*qNextTarget[argmax(qNextTarget)]
}

// huberGradient returns the derivative of the Huber loss with threshold delta
// at the error e = prediction − target, and the loss itself. With delta zero
// it is the squared error, ½e², whose derivative is e.
//
// The Huber loss keeps a single large error from dominating an update: beyond
// delta the gradient stays at delta.
func huberGradient(e, delta float64) (grad, loss float64) {
	if delta <= 0 {
		return e, 0.5 * e * e
	}
	a := math.Abs(e)
	if a <= delta {
		return e, 0.5 * e * e
	}
	return math.Copysign(delta, e), delta * (a - delta/2)
}

// argmax returns the index of the largest value, the first on ties.
func argmax(v []float64) int {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}
