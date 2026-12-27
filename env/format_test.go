package env

import (
	"bytes"
	"testing"

	"github.com/breskos/gopher-reward/internal/formattest"
)

// TestStoredObsStatsFormatV1 reads stored observation statistics of version 1
// (see internal/formattest) and compares their count, mean and standard
// deviation with the stored values.
func TestStoredObsStatsFormatV1(t *testing.T) {
	const file = "obs-stats-v1.json"
	if *formattest.Update {
		s, err := NewObsStats(3)
		if err != nil {
			t.Fatal(err)
		}
		for _, p := range formattest.Probes {
			if err := s.Add(p[:3]); err != nil {
				t.Fatal(err)
			}
		}
		var buf bytes.Buffer
		if err := s.Write(&buf); err != nil {
			t.Fatal(err)
		}
		formattest.Write(t, file, buf.Bytes())
	}
	s, err := ReadObsStats(bytes.NewReader(formattest.Read(t, file)))
	if err != nil {
		t.Fatalf("stored statistics of version 1 no longer read: %v", err)
	}
	got := append(append([]float64{float64(s.Count())}, s.Mean()...), s.Std()...)
	formattest.Values(t, "obs-stats-v1.values.json", got, 1e-12)
}
