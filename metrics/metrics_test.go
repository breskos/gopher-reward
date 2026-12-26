package metrics

import (
	"bytes"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
)

// sample is one parsed line of the exposition format.
type sample struct {
	name  string
	le    string // the le label of a bucket, empty otherwise
	value float64
}

// parsed is a family read from the output: its type and its samples.
type parsed struct {
	typ     string
	help    string
	samples []sample
}

// parseExposition is a parser for the text exposition format written in the tests,
// independent of the writer. It checks that each family has a HELP line and a TYPE
// line before its samples, and that every sample is a number.
func parseExposition(t *testing.T, text string) map[string]*parsed {
	t.Helper()
	families := map[string]*parsed{}
	var current string
	for _, line := range strings.Split(strings.TrimSuffix(text, "\n"), "\n") {
		switch {
		case strings.HasPrefix(line, "# HELP "):
			parts := strings.SplitN(strings.TrimPrefix(line, "# HELP "), " ", 2)
			if len(parts) != 2 {
				t.Fatalf("HELP without text: %q", line)
			}
			current = parts[0]
			families[current] = &parsed{help: parts[1]}
		case strings.HasPrefix(line, "# TYPE "):
			parts := strings.Fields(strings.TrimPrefix(line, "# TYPE "))
			if len(parts) != 2 || parts[0] != current {
				t.Fatalf("TYPE %q does not follow HELP for %q", line, current)
			}
			families[current].typ = parts[1]
		default:
			fields := strings.Fields(line)
			if len(fields) != 2 {
				t.Fatalf("sample %q does not have a name and a value", line)
			}
			v, err := strconv.ParseFloat(fields[1], 64)
			if err != nil && fields[1] != "+Inf" && fields[1] != "-Inf" && fields[1] != "NaN" {
				t.Fatalf("value of %q is not a number: %v", line, err)
			}
			if v == 0 && fields[1] == "+Inf" {
				v = math.Inf(1)
			}
			s := sample{name: fields[0], value: v}
			if i := strings.Index(fields[0], `{le="`); i >= 0 {
				s.name = fields[0][:i]
				s.le = strings.TrimSuffix(fields[0][i+len(`{le="`):], `"}`)
			}
			family := strings.TrimSuffix(strings.TrimSuffix(strings.TrimSuffix(s.name, "_bucket"), "_sum"), "_count")
			f, ok := families[family]
			if !ok {
				t.Fatalf("sample %q has no HELP line before it", line)
			}
			f.samples = append(f.samples, s)
		}
	}
	return families
}

func render(t *testing.T, r *Registry) string {
	t.Helper()
	var buf bytes.Buffer
	n, err := r.WriteTo(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if n != int64(buf.Len()) {
		t.Fatalf("WriteTo reports %d bytes, wrote %d", n, buf.Len())
	}
	return buf.String()
}

func TestCounterGaugeAndTheirValues(t *testing.T) {
	r := NewRegistry()
	c, err := r.NewCounter("decisions_total", "Decisions taken.")
	if err != nil {
		t.Fatal(err)
	}
	g, err := r.NewGauge("exploration_floor", "Current exploration floor.")
	if err != nil {
		t.Fatal(err)
	}
	c.Inc()
	c.Add(2.5)
	c.Add(-4) // ignored
	c.Add(math.NaN())
	if c.Value() != 3.5 {
		t.Errorf("counter %v, want 3.5", c.Value())
	}
	g.Set(0.2)
	g.Add(-0.05)
	if math.Abs(g.Value()-0.15) > 1e-12 {
		t.Errorf("gauge %v, want 0.15", g.Value())
	}
	f := parseExposition(t, render(t, r))
	if f["decisions_total"].typ != "counter" || f["decisions_total"].samples[0].value != 3.5 {
		t.Errorf("counter family %+v", f["decisions_total"])
	}
	if f["exploration_floor"].typ != "gauge" || f["exploration_floor"].help != "Current exploration floor." {
		t.Errorf("gauge family %+v", f["exploration_floor"])
	}
}

func TestHistogramBucketsAreCumulative(t *testing.T) {
	r := NewRegistry()
	h, err := r.NewHistogram("reward", "Rewards received.", []float64{0, 1, 5})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range []float64{-1, 0, 0.5, 1, 3, 7, 100, math.NaN()} {
		h.Observe(v) // NaN is ignored
	}
	if h.Count() != 7 {
		t.Fatalf("count %d, want 7", h.Count())
	}
	if h.Sum() != 110.5 {
		t.Fatalf("sum %v, want 110.5", h.Sum())
	}
	f := parseExposition(t, render(t, r))["reward"]
	if f.typ != "histogram" {
		t.Fatalf("type %q", f.typ)
	}
	want := map[string]float64{"0": 2, "1": 4, "5": 5, "+Inf": 7}
	var prev float64
	for _, s := range f.samples {
		if s.le == "" {
			continue
		}
		if s.value < prev {
			t.Errorf("bucket le=%s has %v, below the previous %v", s.le, s.value, prev)
		}
		prev = s.value
		if w, ok := want[s.le]; ok && s.value != w {
			t.Errorf("bucket le=%s has %v, want %v", s.le, s.value, w)
		}
	}
	var sumSeen, countSeen bool
	for _, s := range f.samples {
		switch s.name {
		case "reward_sum":
			sumSeen = s.value == 110.5
		case "reward_count":
			countSeen = s.value == 7
		}
	}
	if !sumSeen || !countSeen {
		t.Errorf("sum or count line missing or wrong: %+v", f.samples)
	}
}

func TestRegistrationChecks(t *testing.T) {
	r := NewRegistry()
	for _, name := range []string{"", "1st", "has space", "dash-name"} {
		if _, err := r.NewCounter(name, "x"); err == nil {
			t.Errorf("name %q accepted", name)
		}
	}
	if _, err := r.NewCounter("ok_name:colon", "x"); err != nil {
		t.Errorf("valid name refused: %v", err)
	}
	if _, err := r.NewGauge("ok_name:colon", "x"); err == nil {
		t.Error("duplicate name accepted")
	}
	bad := map[string][]float64{
		"none":       nil,
		"decreasing": {1, 0},
		"repeated":   {1, 1},
		"infinite":   {math.Inf(1)},
		"NaN":        {math.NaN()},
	}
	for name, b := range bad {
		if _, err := r.NewHistogram("h_"+strings.ReplaceAll(name, " ", "_"), "x", b); !errors.Is(err, ErrBuckets) {
			t.Errorf("%s buckets: %v, want ErrBuckets", name, err)
		}
	}
}

func TestHelpTextIsEscaped(t *testing.T) {
	r := NewRegistry()
	if _, err := r.NewCounter("c", "first line\nsecond \\ line"); err != nil {
		t.Fatal(err)
	}
	text := render(t, r)
	if strings.Count(text, "\n") != 3 {
		t.Errorf("help text broke the lines: %q", text)
	}
	if !strings.Contains(text, `first line\nsecond \\ line`) {
		t.Errorf("help text not escaped: %q", text)
	}
}

func TestSpecialValuesAreWritten(t *testing.T) {
	r := NewRegistry()
	g, _ := r.NewGauge("g", "x")
	g.Set(math.Inf(-1))
	text := render(t, r)
	if !strings.Contains(text, "g -Inf\n") {
		t.Errorf("negative infinity not written: %q", text)
	}
	g.Set(math.NaN())
	if !strings.Contains(render(t, r), "g NaN\n") {
		t.Error("NaN not written")
	}
}

func TestHandlerServesTheExposition(t *testing.T) {
	r := NewRegistry()
	c, _ := r.NewCounter("served_total", "Requests.")
	c.Add(3)
	rec := httptest.NewRecorder()
	r.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/metrics", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("status %d", rec.Code)
	}
	if ct := rec.Header().Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Errorf("content type %q", ct)
	}
	f := parseExposition(t, rec.Body.String())
	if f["served_total"].samples[0].value != 3 {
		t.Errorf("served %+v", f["served_total"])
	}
}

// failingWriter fails after n bytes, so that the writers' errors are checked.
type failingWriter struct{ left int }

func (f *failingWriter) Write(p []byte) (int, error) {
	if len(p) > f.left {
		n := f.left
		f.left = 0
		return n, errors.New("disk full")
	}
	f.left -= len(p)
	return len(p), nil
}

func TestWriteErrorsAreReturned(t *testing.T) {
	r := NewRegistry()
	c, _ := r.NewCounter("c", "x")
	c.Inc()
	h, _ := r.NewHistogram("h", "y", []float64{1})
	h.Observe(0.5)
	total := len(render(t, r))
	for left := range total { // every cut short of the whole output is reported
		if _, err := r.WriteTo(&failingWriter{left: left}); err == nil {
			t.Fatalf("write failing after %d of %d bytes was not reported", left, total)
		}
	}
}

// TestConcurrentUpdatesAreExact checks that many goroutines add up exactly.
func TestConcurrentUpdatesAreExact(t *testing.T) {
	r := NewRegistry()
	c, _ := r.NewCounter("busy_total", "x")
	h, _ := r.NewHistogram("busy_seconds", "y", []float64{0.5})
	g, _ := r.NewGauge("busy_level", "z")
	const workers, per = 8, 2000
	var wg sync.WaitGroup
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range per {
				c.Inc()
				h.Observe(0.25)
				g.Add(1)
				_ = render(t, r)
			}
		}()
	}
	wg.Wait()
	if c.Value() != workers*per || h.Count() != workers*per || g.Value() != workers*per {
		t.Fatalf("counter %v, count %d, gauge %v; want %d each", c.Value(), h.Count(), g.Value(), workers*per)
	}
}

// TestRenderSortsByName checks the order of the families.
func TestRenderSortsByName(t *testing.T) {
	r := NewRegistry()
	for _, n := range []string{"zeta", "alpha", "mid"} {
		if _, err := r.NewCounter(n, "x"); err != nil {
			t.Fatal(err)
		}
	}
	text := render(t, r)
	a, m, z := strings.Index(text, "alpha"), strings.Index(text, "mid"), strings.Index(text, "zeta")
	if a >= m || m >= z {
		t.Errorf("families not sorted: %d %d %d", a, m, z)
	}
}

func TestFuncInstrumentsReadTheirValueAtWrite(t *testing.T) {
	reg := NewRegistry()
	n := 1.0
	if err := reg.NewCounterFunc("events_total", "Events.", func() float64 { return n }); err != nil {
		t.Fatal(err)
	}
	if err := reg.NewGaugeFunc("level", "Level.", func() float64 { return -n }); err != nil {
		t.Fatal(err)
	}
	var b strings.Builder
	if _, err := reg.WriteTo(&b); err != nil {
		t.Fatal(err)
	}
	n = 5
	var b2 strings.Builder
	if _, err := reg.WriteTo(&b2); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"# TYPE events_total counter\nevents_total 1\n", "# TYPE level gauge\nlevel -1\n"} {
		if !strings.Contains(b.String(), want) {
			t.Errorf("first write misses %q:\n%s", want, b.String())
		}
	}
	if !strings.Contains(b2.String(), "events_total 5\n") || !strings.Contains(b2.String(), "level -5\n") {
		t.Errorf("second write did not read the new value:\n%s", b2.String())
	}
	if err := reg.NewGaugeFunc("level", "Again.", func() float64 { return 0 }); err == nil {
		t.Error("a duplicate name was accepted")
	}
	if err := reg.NewCounterFunc("nil_fn", "No function.", nil); err == nil {
		t.Error("a nil function was accepted")
	}
	if err := reg.NewGaugeFunc("1bad", "Bad name.", func() float64 { return 0 }); err == nil {
		t.Error("a bad name was accepted")
	}
}
