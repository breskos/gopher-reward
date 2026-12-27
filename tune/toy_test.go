package tune

import (
	"context"
	"math"
)

// toySpace and toy are the known objective of the tests and the gate: a bump
// with the value 1 at a learning rate of 3e-4, x = 0.3, n = 7 and the choice
// "b", falling off with the distance in each parameter's scale.
var toySpace = Space{
	LogUniform("LearningRate", 1e-5, 1e-1),
	Uniform("X", 0, 1),
	Int("N", 1, 20),
	Choice("Kind", "a", "b", "c"),
}

func toy(_ context.Context, t *Trial) (float64, error) {
	p := t.Params
	d := (math.Log10(p.Float("LearningRate")) - math.Log10(3e-4)) / 1.5
	e := (p.Float("X") - 0.3) / 0.4
	f := float64(p.Int("N")-7) / 8
	pen := 0.0
	if p.String("Kind") != "b" {
		pen = 0.5
	}
	return math.Exp(-(d*d + e*e + f*f) - pen), nil
}
