package metrics

import (
	"fmt"
	"io"
	"regexp"
	"slices"
	"strings"
	"sync"
)

var labelRE = regexp.MustCompile(`^[a-zA-Z_][a-zA-Z0-9_]*$`)

// family is the part of a labelled instrument that its kinds share: the
// label names and one series per combination of label values.
type family[T any] struct {
	n      string
	help   string
	typ    string
	labels []string
	mu     sync.Mutex
	series map[string]*series[T]
	make   func() *T
	value  func(*T) float64
}

type series[T any] struct {
	values []string
	inst   *T
}

func newFamily[T any](name, help, typ string, labels []string, mk func() *T, value func(*T) float64) (*family[T], error) {
	if len(labels) == 0 {
		return nil, fmt.Errorf("metrics: %q needs at least one label name; use the instrument without labels for one series", name)
	}
	for i, l := range labels {
		switch {
		case !labelRE.MatchString(l) || strings.HasPrefix(l, "__"):
			return nil, fmt.Errorf("metrics: %q is not a valid label name; use letters, digits and underscores, not starting with a digit or two underscores", l)
		case slices.Contains(labels[:i], l):
			return nil, fmt.Errorf("metrics: label %q is given twice", l)
		}
	}
	return &family[T]{n: name, help: help, typ: typ, labels: slices.Clone(labels), series: map[string]*series[T]{}, make: mk, value: value}, nil
}

// with returns the instrument of the label values, creating it on first use.
func (f *family[T]) with(values []string) (*T, error) {
	if len(values) != len(f.labels) {
		return nil, fmt.Errorf("metrics: %q has the labels %v, got %d values", f.n, f.labels, len(values))
	}
	key := strings.Join(values, "\xff")
	f.mu.Lock()
	defer f.mu.Unlock()
	if s, ok := f.series[key]; ok {
		return s.inst, nil
	}
	s := &series[T]{values: slices.Clone(values), inst: f.make()}
	f.series[key] = s
	return s.inst, nil
}

func (f *family[T]) name() string { return f.n }

// write writes the header and one line per series, sorted by the label values.
func (f *family[T]) write(w io.Writer) error {
	f.mu.Lock()
	ss := make([]*series[T], 0, len(f.series))
	for _, s := range f.series {
		ss = append(ss, s)
	}
	f.mu.Unlock()
	slices.SortFunc(ss, func(a, b *series[T]) int { return slices.Compare(a.values, b.values) })
	if err := writeHeader(w, f.n, f.help, f.typ); err != nil {
		return err
	}
	for _, s := range ss {
		if _, err := fmt.Fprintf(w, "%s{%s} %s\n", f.n, labelPairs(f.labels, s.values), formatFloat(f.value(s.inst))); err != nil {
			return err
		}
	}
	return nil
}

// labelPairs writes the labels as name="value" pairs, with the value escaped.
func labelPairs(names, values []string) string {
	var b strings.Builder
	for i, n := range names {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(n)
		b.WriteString(`="`)
		for j := 0; j < len(values[i]); j++ {
			switch c := values[i][j]; c {
			case '\\':
				b.WriteString(`\\`)
			case '"':
				b.WriteString(`\"`)
			case '\n':
				b.WriteString(`\n`)
			default:
				b.WriteByte(c)
			}
		}
		b.WriteByte('"')
	}
	return b.String()
}

// CounterVec is a counter with labels: one series per combination of label
// values, created on first use.
type CounterVec struct{ f *family[Counter] }

// NewCounterVec registers a counter with the given label names.
func (r *Registry) NewCounterVec(name, help string, labels ...string) (*CounterVec, error) {
	f, err := newFamily(name, help, "counter", labels, func() *Counter { return &Counter{n: name, help: help} }, (*Counter).Value)
	if err != nil {
		return nil, err
	}
	if err := r.register(f); err != nil {
		return nil, err
	}
	return &CounterVec{f: f}, nil
}

// With returns the counter of the label values, one per label name in the
// order of NewCounterVec. Keep the counter to avoid the lookup on a hot path.
func (v *CounterVec) With(values ...string) (*Counter, error) { return v.f.with(values) }

// GaugeVec is a gauge with labels: one series per combination of label values,
// created on first use.
type GaugeVec struct{ f *family[Gauge] }

// NewGaugeVec registers a gauge with the given label names.
func (r *Registry) NewGaugeVec(name, help string, labels ...string) (*GaugeVec, error) {
	f, err := newFamily(name, help, "gauge", labels, func() *Gauge { return &Gauge{n: name, help: help} }, (*Gauge).Value)
	if err != nil {
		return nil, err
	}
	if err := r.register(f); err != nil {
		return nil, err
	}
	return &GaugeVec{f: f}, nil
}

// With returns the gauge of the label values, one per label name in the order
// of NewGaugeVec.
func (v *GaugeVec) With(values ...string) (*Gauge, error) { return v.f.with(values) }
