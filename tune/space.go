// Package tune searches for a good configuration of a learner: random search
// and a tree-structured Parzen estimator over a [Space] of parameters, pruning
// of trials that fall behind (the median rule), trials in parallel, results as
// JSON and the best configuration as Go code.
//
// A search is reproducible for a seed, also with trials in parallel: trials
// run in rounds of Parallel, and each round is chosen from the trials of the
// rounds before it, never from a trial still running. The objective must be
// reproducible for its parameters too, for example by training with a fixed
// seed.
//
// The search maximizes. To minimize a loss, return its negative.
package tune

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"strconv"
	"strings"
)

// Kind is the kind of a parameter.
type Kind int

// The kinds of parameters.
const (
	// KindUniform is a number drawn uniformly from [Low, High].
	KindUniform Kind = iota
	// KindLogUniform is a positive number whose logarithm is uniform in
	// [log Low, log High]: a learning rate, a penalty.
	KindLogUniform
	// KindInt is an integer in [Low, High], each one equally likely.
	KindInt
	// KindChoice is one of a list of strings.
	KindChoice
)

func (k Kind) String() string {
	switch k {
	case KindUniform:
		return "uniform"
	case KindLogUniform:
		return "log-uniform"
	case KindInt:
		return "int"
	case KindChoice:
		return "choice"
	}
	return "Kind(" + strconv.Itoa(int(k)) + ")"
}

// Dim is one parameter of a space.
type Dim struct {
	// Name is the name of the parameter, used in the results and as the field
	// name in the Go code of the best configuration.
	Name string
	Kind Kind
	// Low and High bound a number; unused for a choice.
	Low, High float64
	// Choices are the values of a choice.
	Choices []string
}

// Uniform returns a number in [low, high].
func Uniform(name string, low, high float64) Dim {
	return Dim{Name: name, Kind: KindUniform, Low: low, High: high}
}

// LogUniform returns a positive number whose logarithm is uniform.
func LogUniform(name string, low, high float64) Dim {
	return Dim{Name: name, Kind: KindLogUniform, Low: low, High: high}
}

// Int returns an integer in [low, high].
func Int(name string, low, high int) Dim {
	return Dim{Name: name, Kind: KindInt, Low: float64(low), High: float64(high)}
}

// Choice returns one of the choices.
func Choice(name string, choices ...string) Dim {
	return Dim{Name: name, Kind: KindChoice, Choices: choices}
}

// Space is the parameters of a search, in the order of the Go code.
type Space []Dim

// Check reports the first parameter that is not well formed.
func (s Space) Check() error {
	if len(s) == 0 {
		return errors.New("tune: an empty space; give at least one parameter")
	}
	seen := map[string]bool{}
	for _, d := range s {
		if d.Name == "" {
			return errors.New("tune: a parameter without a name")
		}
		if seen[d.Name] {
			return fmt.Errorf("tune: parameter %q appears twice", d.Name)
		}
		seen[d.Name] = true
		switch d.Kind {
		case KindUniform, KindLogUniform, KindInt:
			if !(d.Low <= d.High) || math.IsInf(d.Low, 0) || math.IsInf(d.High, 0) {
				return fmt.Errorf("tune: parameter %q has the bounds [%v, %v]; they must be finite with Low ≤ High", d.Name, d.Low, d.High)
			}
			if d.Kind == KindLogUniform && !(d.Low > 0) {
				return fmt.Errorf("tune: log-uniform parameter %q needs Low > 0, got %v", d.Name, d.Low)
			}
			if d.Kind == KindInt && (d.Low != math.Trunc(d.Low) || d.High != math.Trunc(d.High)) {
				return fmt.Errorf("tune: integer parameter %q has bounds that are not integers", d.Name)
			}
		case KindChoice:
			if len(d.Choices) == 0 {
				return fmt.Errorf("tune: choice %q has no values", d.Name)
			}
		default:
			return fmt.Errorf("tune: parameter %q has the unknown kind %v", d.Name, d.Kind)
		}
	}
	return nil
}

// unit maps a value of d to [0, 1], the space in which the samplers work: the
// logarithm for a log-uniform parameter, the index for a choice.
func (d Dim) unit(v float64) float64 {
	switch d.Kind {
	case KindLogUniform:
		if d.High == d.Low {
			return 0.5
		}
		return (math.Log(v) - math.Log(d.Low)) / (math.Log(d.High) - math.Log(d.Low))
	case KindChoice:
		return v
	}
	if d.High == d.Low {
		return 0.5
	}
	return (v - d.Low) / (d.High - d.Low)
}

// value maps u in [0, 1] back to a value of d; a choice takes an index.
func (d Dim) value(u float64) float64 {
	u = math.Max(0, math.Min(1, u))
	switch d.Kind {
	case KindLogUniform:
		// Rounding in the logarithm can step just outside the bounds.
		return math.Max(d.Low, math.Min(d.High, math.Exp(math.Log(d.Low)+u*(math.Log(d.High)-math.Log(d.Low)))))
	case KindInt:
		return math.Min(d.High, math.Floor(d.Low+u*(d.High-d.Low+1)))
	case KindChoice:
		return math.Min(float64(len(d.Choices)-1), math.Floor(u*float64(len(d.Choices))))
	}
	return d.Low + u*(d.High-d.Low)
}

// Params holds the values of one trial: numbers, integers as numbers, and the
// index of every choice.
type Params struct {
	space  Space
	values map[string]float64
}

func (p Params) dim(name string, kinds ...Kind) (Dim, float64) {
	for _, d := range p.space {
		if d.Name == name {
			if !slices.Contains(kinds, d.Kind) {
				panic(fmt.Sprintf("tune: parameter %q is a %v", name, d.Kind))
			}
			return d, p.values[name]
		}
	}
	panic(fmt.Sprintf("tune: no parameter %q in the space", name))
}

// Float returns the value of a uniform or log-uniform parameter. It panics for
// a name that is not in the space or not a number, a programming error.
func (p Params) Float(name string) float64 {
	_, v := p.dim(name, KindUniform, KindLogUniform)
	return v
}

// Int returns the value of an integer parameter; it panics like Float.
func (p Params) Int(name string) int {
	_, v := p.dim(name, KindInt)
	return int(v)
}

// String returns the value of a choice; it panics like Float.
func (p Params) String(name string) string {
	d, v := p.dim(name, KindChoice)
	return d.Choices[int(v)]
}

// Map returns the values by name: numbers as float64, integers as int and
// choices as string.
func (p Params) Map() map[string]any {
	out := make(map[string]any, len(p.space))
	for _, d := range p.space {
		v := p.values[d.Name]
		switch d.Kind {
		case KindInt:
			out[d.Name] = int(v)
		case KindChoice:
			out[d.Name] = d.Choices[int(v)]
		default:
			out[d.Name] = v
		}
	}
	return out
}

// GoCode returns the values as the fields of a Go composite literal, one per
// line in the order of the space, for example "LearningRate: 0.0003,". A
// choice is written as a string; change it to the constant it names.
func (p Params) GoCode() string {
	var b strings.Builder
	for _, d := range p.space {
		v := p.values[d.Name]
		switch d.Kind {
		case KindInt:
			fmt.Fprintf(&b, "%s: %d,\n", d.Name, int(v))
		case KindChoice:
			fmt.Fprintf(&b, "%s: %q,\n", d.Name, d.Choices[int(v)])
		default:
			fmt.Fprintf(&b, "%s: %s,\n", d.Name, strconv.FormatFloat(v, 'g', 4, 64))
		}
	}
	return b.String()
}

// median returns the median of v, which must not be empty.
func median(v []float64) float64 {
	s := slices.Clone(v)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}
