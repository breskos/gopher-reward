package metrics

import (
	"bytes"
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
)

type failWriter struct{ after int }

func (f *failWriter) Write(p []byte) (int, error) {
	if f.after <= 0 {
		return 0, errors.New("closed")
	}
	f.after--
	return len(p), nil
}

func TestCounterAndGaugeVecWriteOneSeriesPerLabelValues(t *testing.T) {
	reg := NewRegistry()
	served, err := reg.NewCounterVec("app_served_total", "Requests served.", "route", "code")
	if err != nil {
		t.Fatal(err)
	}
	queue, err := reg.NewGaugeVec("app_queue", "Jobs waiting.", "pool")
	if err != nil {
		t.Fatal(err)
	}
	ok, _ := served.With("/a", "200")
	ok.Add(2)
	again, _ := served.With("/a", "200")
	again.Inc()
	odd, _ := served.With(`q"\`+"\n", "500")
	odd.Inc()
	g, _ := queue.With("main")
	g.Set(4)
	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	want := `# HELP app_queue Jobs waiting.
# TYPE app_queue gauge
app_queue{pool="main"} 4
# HELP app_served_total Requests served.
# TYPE app_served_total counter
app_served_total{route="/a",code="200"} 3
app_served_total{route="q\"\\\n",code="500"} 1
`
	if buf.String() != want {
		t.Fatalf("wrote\n%s\nwant\n%s", buf.String(), want)
	}
}

func TestVecRefusals(t *testing.T) {
	reg := NewRegistry()
	for name, labels := range map[string][]string{
		"none":     nil,
		"digit":    {"1a"},
		"reserved": {"__x"},
		"twice":    {"a", "a"},
		"bad char": {"a-b"},
	} {
		if _, err := reg.NewCounterVec("c_"+strings.ReplaceAll(name, " ", "_"), "", labels...); err == nil {
			t.Errorf("counter, %s: accepted", name)
		}
		if _, err := reg.NewGaugeVec("g_"+strings.ReplaceAll(name, " ", "_"), "", labels...); err == nil {
			t.Errorf("gauge, %s: accepted", name)
		}
	}
	c, err := reg.NewCounterVec("c", "", "a")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := reg.NewCounterVec("c", "", "a"); err == nil {
		t.Error("a name registered twice was accepted")
	}
	if _, err := reg.NewGaugeVec("c", "", "a"); err == nil {
		t.Error("a gauge with a counter's name was accepted")
	}
	if _, err := reg.NewCounterVec("bad name", "", "a"); err == nil {
		t.Error("a bad metric name was accepted")
	}
	if _, err := c.With(); err == nil {
		t.Error("With without values was accepted")
	}
	if _, err := c.With("x", "y"); err == nil {
		t.Error("With with too many values was accepted")
	}
	// An empty family writes its header only, and a failing writer is reported.
	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil || strings.Count(buf.String(), "\n") != 2 {
		t.Fatalf("empty family: %q, %v", buf.String(), err)
	}
	x, _ := c.With("x")
	x.Inc()
	for after := range 2 {
		if _, err := reg.WriteTo(&failWriter{after: after}); err == nil {
			t.Errorf("a writer failing after %d writes: no error", after)
		}
	}
}

// Series created and incremented from many goroutines add up.
func TestCounterVecIsSafeForConcurrentUse(t *testing.T) {
	reg := NewRegistry()
	c, _ := reg.NewCounterVec("c_total", "", "worker")
	var wg sync.WaitGroup
	for w := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 1000 {
				s, _ := c.With([]string{"even", "odd"}[w%2])
				s.Inc()
			}
		}()
	}
	wg.Wait()
	even, _ := c.With("even")
	odd, _ := c.With("odd")
	if even.Value() != 4000 || odd.Value() != 4000 {
		t.Fatalf("even %v, odd %v", even.Value(), odd.Value())
	}
}

func TestTrainingSetsItsGauges(t *testing.T) {
	reg := NewRegistry()
	tm, err := NewTraining(reg, "run")
	if err != nil {
		t.Fatal(err)
	}
	tm.Report(3, 384, 21.5)
	tm.Report(4, 512, math.NaN())
	var buf bytes.Buffer
	if _, err := reg.WriteTo(&buf); err != nil {
		t.Fatal(err)
	}
	for _, line := range []string{"run_updates 4\n", "run_steps 512\n", "run_mean_return 21.5\n"} {
		if !strings.Contains(buf.String(), line) {
			t.Errorf("missing %q in\n%s", line, buf.String())
		}
	}
	for _, name := range []string{"run_updates", "run_steps", "run_mean_return"} {
		reg2 := NewRegistry()
		if _, err := reg2.NewGauge(name, ""); err != nil {
			t.Fatal(err)
		}
		if _, err := NewTraining(reg2, "run"); err == nil {
			t.Errorf("%s taken: accepted", name)
		}
	}
}
