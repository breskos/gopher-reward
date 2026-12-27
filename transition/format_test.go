package transition

import (
	"bytes"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredLogFormatV1 reads a stored transition log of format version 1 (see
// internal/formattest): a full ring buffer that has wrapped, with costs and
// probabilities, and compares every stored value with the stored list.
func TestStoredLogFormatV1(t *testing.T) {
	const file = "log-v1.json"
	if *formattest.Update {
		l, err := NewLog(8)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < 11; i++ {
			p := formattest.Probes[i%len(formattest.Probes)]
			if err := l.Append(Transition{
				State: p[:2], Action: []float64{float64(i % 3)}, Reward: float64(i) / 4,
				NextState: p[2:4], Done: i%4 == 3, Probability: 0.5, Cost: float64(i%2) * 0.25,
			}); err != nil {
				t.Fatal(err)
			}
		}
		var buf bytes.Buffer
		if err := l.Encode(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, file, buf.Bytes())
	}
	l, err := Decode(bytes.NewReader(formattest.Read(t, file)))
	if err != nil {
		t.Fatalf("a stored log of version 1 no longer reads: %v", err)
	}
	got := []float64{float64(l.Len()), float64(l.Capacity())}
	for _, tr := range l.Snapshot() {
		done := 0.0
		if tr.Done {
			done = 1
		}
		got = append(got, tr.State...)
		got = append(got, tr.Action...)
		got = append(got, tr.Reward)
		got = append(got, tr.NextState...)
		got = append(got, done, tr.Probability, tr.Cost)
	}
	formattest.Values(t, "log-v1.values.json", got, 0)
}
