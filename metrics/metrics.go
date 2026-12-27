// Package metrics has counters, gauges and histograms without dependencies, a
// registry that names them, and a handler that writes them in the text exposition
// format. It is meant for services that run an agent or a training loop and want
// the numbers in the monitoring they already have.
//
// Every instrument is safe for concurrent use. CounterVec and GaugeVec have
// labels, one series per combination of label values; the other instruments
// have one series. Training holds the gauges of a training loop.
package metrics

import (
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"regexp"
	"slices"
	"sort"
	"strconv"
	"sync"
	"sync/atomic"
)

var nameRE = regexp.MustCompile(`^[a-zA-Z_:][a-zA-Z0-9_:]*$`)

// Registry names instruments and writes them. The zero value is not usable; use
// NewRegistry.
type Registry struct {
	mu      sync.Mutex
	metrics []collector
	names   map[string]bool
}

// collector is an instrument that the registry can write.
type collector interface {
	write(w io.Writer) error
	name() string
}

// NewRegistry returns an empty registry.
func NewRegistry() *Registry {
	return &Registry{names: map[string]bool{}}
}

// register checks the name and adds the instrument.
func (r *Registry) register(c collector) error {
	if !nameRE.MatchString(c.name()) {
		return fmt.Errorf("metrics: %q is not a valid metric name; use letters, digits, underscores and colons, not starting with a digit", c.name())
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.names[c.name()] {
		return fmt.Errorf("metrics: %q is already registered; choose another name", c.name())
	}
	r.names[c.name()] = true
	r.metrics = append(r.metrics, c)
	return nil
}

// WriteTo writes every instrument in the text exposition format, sorted by name.
func (r *Registry) WriteTo(w io.Writer) (int64, error) {
	r.mu.Lock()
	ms := slices.Clone(r.metrics)
	r.mu.Unlock()
	sort.Slice(ms, func(i, j int) bool { return ms[i].name() < ms[j].name() })
	cw := &countWriter{w: w}
	for _, m := range ms {
		if err := m.write(cw); err != nil {
			return cw.n, err
		}
	}
	return cw.n, nil
}

// Handler serves the registry as text/plain in the exposition format.
func (r *Registry) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		if _, err := r.WriteTo(w); err != nil {
			// The client has gone or the connection failed; there is nothing to report to.
			return
		}
	})
}

type countWriter struct {
	w io.Writer
	n int64
}

func (c *countWriter) Write(p []byte) (int, error) {
	n, err := c.w.Write(p)
	c.n += int64(n)
	return n, err
}

// float is a float64 that is read and written atomically.
type float struct{ bits atomic.Uint64 }

func (f *float) load() float64 { return math.Float64frombits(f.bits.Load()) }

func (f *float) store(v float64) { f.bits.Store(math.Float64bits(v)) }

// add adds v with a compare-and-swap loop.
func (f *float) add(v float64) {
	for {
		old := f.bits.Load()
		next := math.Float64bits(math.Float64frombits(old) + v)
		if f.bits.CompareAndSwap(old, next) {
			return
		}
	}
}

// Counter is a value that only goes up.
type Counter struct {
	n    string
	help string
	v    float
}

// NewCounter registers a counter.
func (r *Registry) NewCounter(name, help string) (*Counter, error) {
	c := &Counter{n: name, help: help}
	if err := r.register(c); err != nil {
		return nil, err
	}
	return c, nil
}

// Inc adds one.
func (c *Counter) Inc() { c.v.add(1) }

// Add adds v. A negative v is ignored: a counter does not go down, and a
// decrement is a sign of a bug that a panic would make worse in a service.
func (c *Counter) Add(v float64) {
	if v < 0 || math.IsNaN(v) {
		return
	}
	c.v.add(v)
}

// Value returns the current value.
func (c *Counter) Value() float64 { return c.v.load() }

func (c *Counter) name() string { return c.n }

func (c *Counter) write(w io.Writer) error {
	return writeScalar(w, c.n, c.help, "counter", c.v.load())
}

// Gauge is a value that goes up and down.
type Gauge struct {
	n    string
	help string
	v    float
}

// NewGauge registers a gauge.
func (r *Registry) NewGauge(name, help string) (*Gauge, error) {
	g := &Gauge{n: name, help: help}
	if err := r.register(g); err != nil {
		return nil, err
	}
	return g, nil
}

// Set sets the value.
func (g *Gauge) Set(v float64) { g.v.store(v) }

// Add adds v, which may be negative.
func (g *Gauge) Add(v float64) { g.v.add(v) }

// Value returns the current value.
func (g *Gauge) Value() float64 { return g.v.load() }

func (g *Gauge) name() string { return g.n }

func (g *Gauge) write(w io.Writer) error {
	return writeScalar(w, g.n, g.help, "gauge", g.v.load())
}

// funcMetric is a counter or a gauge whose value is read from a function when
// the registry is written, for values that another type already keeps.
type funcMetric struct {
	n    string
	help string
	typ  string
	fn   func() float64
}

// NewCounterFunc registers a counter whose value is fn() at the time of each
// write. fn must be safe for concurrent use and must not go down; the registry
// does not check that.
func (r *Registry) NewCounterFunc(name, help string, fn func() float64) error {
	return r.newFunc(name, help, "counter", fn)
}

// NewGaugeFunc registers a gauge whose value is fn() at the time of each write.
// fn must be safe for concurrent use.
func (r *Registry) NewGaugeFunc(name, help string, fn func() float64) error {
	return r.newFunc(name, help, "gauge", fn)
}

func (r *Registry) newFunc(name, help, typ string, fn func() float64) error {
	if fn == nil {
		return fmt.Errorf("metrics: %q needs a function that returns its value", name)
	}
	return r.register(&funcMetric{n: name, help: help, typ: typ, fn: fn})
}

func (f *funcMetric) name() string { return f.n }

func (f *funcMetric) write(w io.Writer) error {
	return writeScalar(w, f.n, f.help, f.typ, f.fn())
}

// Histogram counts observations in buckets and keeps their sum. The bucket bounds
// are upper bounds; an observation counts in every bucket whose bound it does not
// exceed, and the exposition adds the +Inf bucket.
type Histogram struct {
	n      string
	help   string
	bounds []float64
	counts []atomic.Uint64 // one per bound: observations at or below the bound and above the one before
	inf    atomic.Uint64   // observations above the last bound
	sum    float
	count  atomic.Uint64
}

// ErrBuckets is returned for bucket bounds that are not finite and strictly
// increasing.
var ErrBuckets = errors.New("metrics: histogram buckets must be finite and strictly increasing")

// NewHistogram registers a histogram with the given upper bounds. The bounds must
// be finite, strictly increasing and not empty.
func (r *Registry) NewHistogram(name, help string, bounds []float64) (*Histogram, error) {
	if len(bounds) == 0 {
		return nil, fmt.Errorf("%w: none given", ErrBuckets)
	}
	for i, b := range bounds {
		if math.IsNaN(b) || math.IsInf(b, 0) || (i > 0 && b <= bounds[i-1]) {
			return nil, fmt.Errorf("%w: bound %d is %v", ErrBuckets, i, b)
		}
	}
	h := &Histogram{n: name, help: help, bounds: slices.Clone(bounds), counts: make([]atomic.Uint64, len(bounds))}
	if err := r.register(h); err != nil {
		return nil, err
	}
	return h, nil
}

// Observe records v. A NaN is ignored.
func (h *Histogram) Observe(v float64) {
	if math.IsNaN(v) {
		return
	}
	i := sort.SearchFloat64s(h.bounds, v) // first bound at or above v
	if i < len(h.bounds) {
		h.counts[i].Add(1)
	} else {
		h.inf.Add(1)
	}
	h.sum.add(v)
	h.count.Add(1)
}

// Count returns the number of observations.
func (h *Histogram) Count() uint64 { return h.count.Load() }

// Sum returns the sum of the observations.
func (h *Histogram) Sum() float64 { return h.sum.load() }

func (h *Histogram) name() string { return h.n }

func (h *Histogram) write(w io.Writer) error {
	if err := writeHeader(w, h.n, h.help, "histogram"); err != nil {
		return err
	}
	var cum uint64
	for i, b := range h.bounds {
		cum += h.counts[i].Load()
		if _, err := fmt.Fprintf(w, "%s_bucket{le=\"%s\"} %d\n", h.n, formatFloat(b), cum); err != nil {
			return err
		}
	}
	cum += h.inf.Load()
	if _, err := fmt.Fprintf(w, "%s_bucket{le=\"+Inf\"} %d\n", h.n, cum); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "%s_sum %s\n", h.n, formatFloat(h.sum.load())); err != nil {
		return err
	}
	_, err := fmt.Fprintf(w, "%s_count %d\n", h.n, h.count.Load())
	return err
}

func writeHeader(w io.Writer, name, help, typ string) error {
	_, err := fmt.Fprintf(w, "# HELP %s %s\n# TYPE %s %s\n", name, escapeHelp(help), name, typ)
	return err
}

func writeScalar(w io.Writer, name, help, typ string, v float64) error {
	if err := writeHeader(w, name, help, typ); err != nil {
		return err
	}
	_, err := fmt.Fprintf(w, "%s %s\n", name, formatFloat(v))
	return err
}

// escapeHelp escapes the backslash and the newline, which the help text may not
// contain on a line of its own.
func escapeHelp(s string) string {
	out := make([]byte, 0, len(s))
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '\\':
			out = append(out, '\\', '\\')
		case '\n':
			out = append(out, '\\', 'n')
		default:
			out = append(out, s[i])
		}
	}
	return string(out)
}

// formatFloat writes a value the way the exposition format reads it.
func formatFloat(v float64) string {
	switch {
	case math.IsNaN(v):
		return "NaN"
	case math.IsInf(v, 1):
		return "+Inf"
	case math.IsInf(v, -1):
		return "-Inf"
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}
