// Package must holds the checks for errors that cannot happen. The networks of
// the algorithms are built with shapes the algorithms choose themselves, so a
// shape error from them is a bug in the algorithm, not a mistake of the caller;
// such an error panics with the message of the error. Errors caused by the
// caller, such as an observation of the wrong size, are returned as usual.
package must

// OK panics if err is not nil.
func OK(err error) {
	if err != nil {
		panic("gopher-reward: internal invariant violated: " + err.Error())
	}
}
