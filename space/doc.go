// Package space describes what an environment observes and what it accepts as
// an action.
//
// A [Space] is either a [Discrete] set {0, …, n-1} or a [Box], a bounded
// interval for every element. Values are always passed as []float64: a
// discrete value is a slice holding its index, so Dim is 1 for Discrete.
// [Space.Encode] turns a value into the vector a network sees: one-hot for a
// Discrete space, a copy for a Box.
package space
