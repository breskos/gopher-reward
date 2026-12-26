package lagrange

import (
	"math"
	"strings"
	"testing"
)

func TestIntegralOnlyIsDualAscent(t *testing.T) {
	c := Controller{Limit: 10, KI: 0.1}
	var s State
	lambda := 0.0
	for _, cost := range []float64{20, 15, 5, 0, 0, 0, 30} {
		s = c.Step(s, cost)
		lambda = math.Max(0, lambda+0.1*(cost-10))
		if math.Abs(s.Lambda-lambda) > 1e-12 {
			t.Fatalf("cost %v: multiplier %v, dual ascent gives %v", cost, s.Lambda, lambda)
		}
	}
}

func TestProportionalReactsAtOnceAndFallsBack(t *testing.T) {
	c := Controller{Limit: 10, KP: 0.5}
	s := c.Step(State{}, 14)
	if math.Abs(s.Lambda-2) > 1e-12 {
		t.Fatalf("multiplier %v after one cost 4 above the limit, want 2", s.Lambda)
	}
	s = c.Step(s, 6)
	if s.Lambda != 0 {
		t.Fatalf("multiplier %v after a cost below the limit, want 0", s.Lambda)
	}
}

func TestSmoothingAveragesTheCost(t *testing.T) {
	c := Controller{Limit: 0, KP: 1, Smoothing: 0.5}
	s := c.Step(State{}, 10)
	if s.Average != 10 || s.Lambda != 10 {
		t.Fatalf("first cost: average %v multiplier %v, want 10 and 10", s.Average, s.Lambda)
	}
	s = c.Step(s, 0)
	if s.Average != 5 || s.Lambda != 5 {
		t.Fatalf("second cost: average %v multiplier %v, want 5 and 5", s.Average, s.Lambda)
	}
}

func TestDerivativeReactsToARiseOnly(t *testing.T) {
	c := Controller{Limit: 100, KI: 1e-9, KD: 2}
	s := c.Step(State{}, 10)
	if s.Lambda > 1e-6 {
		t.Fatalf("first cost has no rise, multiplier %v", s.Lambda)
	}
	s = c.Step(s, 13)
	if math.Abs(s.Lambda-6) > 1e-6 {
		t.Fatalf("rise of 3 with KD 2 gives %v, want 6", s.Lambda)
	}
	s = c.Step(s, 1)
	if s.Lambda > 1e-6 {
		t.Fatalf("a fall must not raise the multiplier, got %v", s.Lambda)
	}
}

func TestIntegralStaysAtZeroOrMore(t *testing.T) {
	c := Controller{Limit: 10, KI: 1, KP: 0.1}
	s := c.Step(State{}, 0)
	if s.Integral != 0 || s.Lambda != 0 {
		t.Fatalf("integral %v multiplier %v, both must stay at zero", s.Integral, s.Lambda)
	}
}

func TestFromLambdaContinuesDualAscent(t *testing.T) {
	c := Controller{Limit: 1, KI: 0.5}
	s := c.Step(FromLambda(3), 3)
	if s.Lambda != 4 {
		t.Fatalf("multiplier %v, want 3 + 0.5·2 = 4", s.Lambda)
	}
}

func TestValidate(t *testing.T) {
	good := Controller{Limit: 1, KI: 0.01}
	if err := good.Validate("x: C"); err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]Controller{
		"negative limit": {Limit: -1, KI: 1},
		"nan limit":      {Limit: math.NaN(), KI: 1},
		"negative KI":    {Limit: 1, KI: -1},
		"inf KP":         {Limit: 1, KI: 1, KP: math.Inf(1)},
		"nan KD":         {Limit: 1, KI: 1, KD: math.NaN()},
		"no gain":        {Limit: 1},
		"smoothing one":  {Limit: 1, KI: 1, Smoothing: 1},
		"smoothing neg":  {Limit: 1, KI: 1, Smoothing: -0.1},
	} {
		err := c.Validate("x: C")
		if err == nil {
			t.Errorf("%s: accepted", name)
			continue
		}
		if !strings.HasPrefix(err.Error(), "x: C") {
			t.Errorf("%s: error %q does not name the caller", name, err)
		}
	}
	if err := (Controller{Limit: 1, KP: 1}).Validate("x"); err != nil {
		t.Fatalf("a proportional-only controller is valid: %v", err)
	}
}

func TestStateCheck(t *testing.T) {
	if err := (State{Integral: 1, Lambda: 2, Average: 3, Started: true}).Check("x"); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]State{
		"nan lambda":        {Lambda: math.NaN()},
		"inf average":       {Average: math.Inf(-1)},
		"negative lambda":   {Lambda: -1},
		"negative integral": {Integral: -1},
	} {
		if err := s.Check("x"); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
