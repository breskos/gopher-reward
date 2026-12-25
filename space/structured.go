package space

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
)

// MultiDiscrete is the product of discrete spaces: a value holds one integer per
// dimension, the i-th in [0, sizes[i]). It describes several decisions at once,
// such as a shelf and a quantity. Its Width is the sum of the sizes: a network
// sees one one-hot block per dimension.
type MultiDiscrete struct {
	sizes []int
}

var _ Space = MultiDiscrete{}

// NewMultiDiscrete returns the product of the spaces {0, …, n-1} for the given
// sizes. It returns an error if there are no sizes or one of them is below 1.
func NewMultiDiscrete(sizes ...int) (MultiDiscrete, error) {
	if len(sizes) == 0 {
		return MultiDiscrete{}, errors.New("space: MultiDiscrete needs at least one dimension; pass the number of choices of each")
	}
	for i, n := range sizes {
		if n < 1 {
			return MultiDiscrete{}, fmt.Errorf("space: MultiDiscrete dimension %d has %d choices; it needs at least 1", i, n)
		}
	}
	return MultiDiscrete{sizes: slices.Clone(sizes)}, nil
}

// Sizes returns a copy of the number of choices of each dimension.
func (m MultiDiscrete) Sizes() []int { return slices.Clone(m.sizes) }

// Dim returns the number of dimensions.
func (m MultiDiscrete) Dim() int { return len(m.sizes) }

// Width returns the sum of the sizes: the one-hot blocks of all dimensions.
func (m MultiDiscrete) Width() int {
	w := 0
	for _, n := range m.sizes {
		w += n
	}
	return w
}

// Contains reports whether x has one integer per dimension, each in its range.
func (m MultiDiscrete) Contains(x []float64) bool {
	if len(x) != len(m.sizes) {
		return false
	}
	for i, v := range x {
		if !(v >= 0 && v < float64(m.sizes[i]) && v == float64(int(v))) {
			return false
		}
	}
	return true
}

// Sample draws every dimension uniformly and independently.
func (m MultiDiscrete) Sample(rng *rand.Rand) []float64 {
	out := make([]float64, len(m.sizes))
	for i, n := range m.sizes {
		out[i] = float64(rng.IntN(n))
	}
	return out
}

// Encode returns the concatenated one-hot blocks of x, one block per dimension.
func (m MultiDiscrete) Encode(x []float64) ([]float64, error) {
	if !m.Contains(x) {
		return nil, fmt.Errorf("%w: %v in MultiDiscrete%v", ErrNotInSpace, x, m.sizes)
	}
	out := make([]float64, 0, m.Width())
	for i, n := range m.sizes {
		block := make([]float64, n)
		block[int(x[i])] = 1
		out = append(out, block...)
	}
	return out, nil
}

// MultiBinary is n independent yes/no values, each 0 or 1.
type MultiBinary struct {
	n int
}

var _ Space = MultiBinary{}

// NewMultiBinary returns the space of n binary values. It returns an error if
// n < 1.
func NewMultiBinary(n int) (MultiBinary, error) {
	if n < 1 {
		return MultiBinary{}, fmt.Errorf("space: MultiBinary needs n >= 1, got %d; n is the number of flags", n)
	}
	return MultiBinary{n: n}, nil
}

// Dim returns the number of flags.
func (b MultiBinary) Dim() int { return b.n }

// Width equals Dim: the flags are passed to a network as they are.
func (b MultiBinary) Width() int { return b.n }

// Contains reports whether x has n elements, each 0 or 1.
func (b MultiBinary) Contains(x []float64) bool {
	if len(x) != b.n {
		return false
	}
	for _, v := range x {
		if v != 0 && v != 1 {
			return false
		}
	}
	return true
}

// Sample sets every flag with probability one half.
func (b MultiBinary) Sample(rng *rand.Rand) []float64 {
	out := make([]float64, b.n)
	for i := range out {
		out[i] = float64(rng.IntN(2))
	}
	return out
}

// Encode returns a copy of x.
func (b MultiBinary) Encode(x []float64) ([]float64, error) {
	if !b.Contains(x) {
		return nil, fmt.Errorf("%w: %v in MultiBinary(%d)", ErrNotInSpace, x, b.n)
	}
	return slices.Clone(x), nil
}

// Named is one part of a Dict: a name and the space of the part.
type Named struct {
	Name  string
	Space Space
}

// Dict is a set of named parts. A value is the concatenation of the values of the
// parts, in the order the parts were given; the layout is fixed by that order, so
// a value can be read back with Part and the offsets of Dim.
type Dict struct {
	names []string
	parts []Space
}

var _ Space = Dict{}

// NewDict returns the dictionary space of the given parts. It returns an error
// if there are no parts, a name is empty or used twice, or a part is nil.
func NewDict(parts ...Named) (Dict, error) {
	if len(parts) == 0 {
		return Dict{}, errors.New("space: Dict needs at least one part; give each part a name and a space")
	}
	d := Dict{}
	seen := map[string]bool{}
	for _, p := range parts {
		if p.Name == "" {
			return Dict{}, errors.New("space: Dict part names must not be empty")
		}
		if seen[p.Name] {
			return Dict{}, fmt.Errorf("space: Dict part name %q is used twice; names must be unique", p.Name)
		}
		if p.Space == nil {
			return Dict{}, fmt.Errorf("space: Dict part %q has no space", p.Name)
		}
		seen[p.Name] = true
		d.names = append(d.names, p.Name)
		d.parts = append(d.parts, p.Space)
	}
	return d, nil
}

// Names returns the part names in order.
func (d Dict) Names() []string { return slices.Clone(d.names) }

// Part returns the space of the named part and whether it exists.
func (d Dict) Part(name string) (Space, bool) {
	for i, n := range d.names {
		if n == name {
			return d.parts[i], true
		}
	}
	return nil, false
}

// Dim returns the sum of the dimensions of the parts.
func (d Dict) Dim() int { return sumDim(d.parts) }

// Width returns the sum of the widths of the parts.
func (d Dict) Width() int { return sumWidth(d.parts) }

// Contains reports whether every part of x lies in its part's space.
func (d Dict) Contains(x []float64) bool { return containsParts(d.parts, x) }

// Sample draws every part.
func (d Dict) Sample(rng *rand.Rand) []float64 { return sampleParts(d.parts, rng) }

// Encode returns the concatenated encodings of the parts.
func (d Dict) Encode(x []float64) ([]float64, error) {
	return encodeParts(d.parts, x, fmt.Sprintf("Dict%v", d.names))
}

// Tuple is an ordered list of spaces. A value is the concatenation of the values
// of its parts.
type Tuple struct {
	parts []Space
}

var _ Space = Tuple{}

// NewTuple returns the tuple space of the given parts. It returns an error if
// there are no parts or a part is nil.
func NewTuple(parts ...Space) (Tuple, error) {
	if len(parts) == 0 {
		return Tuple{}, errors.New("space: Tuple needs at least one part")
	}
	for i, p := range parts {
		if p == nil {
			return Tuple{}, fmt.Errorf("space: Tuple part %d has no space", i)
		}
	}
	return Tuple{parts: slices.Clone(parts)}, nil
}

// Dim returns the sum of the dimensions of the parts.
func (t Tuple) Dim() int { return sumDim(t.parts) }

// Width returns the sum of the widths of the parts.
func (t Tuple) Width() int { return sumWidth(t.parts) }

// Contains reports whether every part of x lies in its part's space.
func (t Tuple) Contains(x []float64) bool { return containsParts(t.parts, x) }

// Sample draws every part.
func (t Tuple) Sample(rng *rand.Rand) []float64 { return sampleParts(t.parts, rng) }

// Encode returns the concatenated encodings of the parts.
func (t Tuple) Encode(x []float64) ([]float64, error) {
	return encodeParts(t.parts, x, "Tuple")
}

func sumDim(parts []Space) int {
	n := 0
	for _, p := range parts {
		n += p.Dim()
	}
	return n
}

func sumWidth(parts []Space) int {
	n := 0
	for _, p := range parts {
		n += p.Width()
	}
	return n
}

func containsParts(parts []Space, x []float64) bool {
	if len(x) != sumDim(parts) {
		return false
	}
	at := 0
	for _, p := range parts {
		if !p.Contains(x[at : at+p.Dim()]) {
			return false
		}
		at += p.Dim()
	}
	return true
}

func sampleParts(parts []Space, rng *rand.Rand) []float64 {
	out := make([]float64, 0, sumDim(parts))
	for _, p := range parts {
		out = append(out, p.Sample(rng)...)
	}
	return out
}

func encodeParts(parts []Space, x []float64, name string) ([]float64, error) {
	if len(x) != sumDim(parts) {
		return nil, fmt.Errorf("%w: %v in %s of dimension %d", ErrNotInSpace, x, name, sumDim(parts))
	}
	out := make([]float64, 0, sumWidth(parts))
	at := 0
	for _, p := range parts {
		enc, err := p.Encode(x[at : at+p.Dim()])
		if err != nil {
			return nil, fmt.Errorf("%s part at %d: %w", name, at, err)
		}
		out = append(out, enc...)
		at += p.Dim()
	}
	return out, nil
}
