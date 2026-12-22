package transition

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func filled(t *testing.T) *Log {
	t.Helper()
	l, err := NewLog(3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		if err := l.Append(tr(float64(i), float64(i)/2)); err != nil {
			t.Fatal(err)
		}
	}
	return l
}

func TestEncodeDecodeRoundTrip(t *testing.T) {
	l := filled(t)
	var buf bytes.Buffer
	if err := l.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if back.Capacity() != 3 || back.Len() != 3 {
		t.Fatalf("capacity %d, len %d", back.Capacity(), back.Len())
	}
	a, b := l.Snapshot(), back.Snapshot()
	for i := range a {
		if a[i].Reward != b[i].Reward || a[i].State[0] != b[i].State[0] || a[i].Probability != b[i].Probability {
			t.Fatalf("transition %d differs after round trip: %+v vs %+v", i, a[i], b[i])
		}
	}
}

func TestSaveLoad(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "log.json")
	l := filled(t)
	if err := Save(path, l); err != nil {
		t.Fatal(err)
	}
	back, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if back.Len() != 3 {
		t.Fatalf("loaded %d transitions", back.Len())
	}
	entries, _ := os.ReadDir(dir)
	if len(entries) != 1 {
		t.Fatalf("temporary files left behind: %d entries", len(entries))
	}
}

func TestSaveFailsForMissingDirectory(t *testing.T) {
	if err := Save(filepath.Join(t.TempDir(), "missing", "log.json"), filled(t)); err == nil {
		t.Fatal("Save into a missing directory returned no error")
	}
}

func TestLoadMissingFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "nope.json")); err == nil {
		t.Fatal("Load of a missing file returned no error")
	}
}

func TestDecodeRejectsInvalidLogs(t *testing.T) {
	valid := `{"version":1,"capacity":2,"state_dim":1,"action_dim":1,"transitions":[` +
		`{"state":[1],"action":[0],"reward":1,"next_state":[2],"done":false,"probability":0.5}]}`
	if _, err := Decode(strings.NewReader(valid)); err != nil {
		t.Fatalf("valid log rejected: %v", err)
	}
	cases := map[string]string{
		"not json":         `{`,
		"unknown field":    `{"version":1,"capacity":2,"extra":1,"transitions":[]}`,
		"wrong version":    `{"version":2,"capacity":2,"transitions":[]}`,
		"zero capacity":    `{"version":1,"capacity":0,"transitions":[]}`,
		"over capacity":    `{"version":1,"capacity":1,"state_dim":1,"action_dim":1,"transitions":[{"state":[1],"action":[0],"next_state":[1],"probability":1},{"state":[1],"action":[0],"next_state":[1],"probability":1}]}`,
		"no dims":          `{"version":1,"capacity":2,"transitions":[{"state":[1],"action":[0],"next_state":[1],"probability":1}]}`,
		"dims mismatch":    `{"version":1,"capacity":2,"state_dim":2,"action_dim":1,"transitions":[{"state":[1],"action":[0],"next_state":[1],"probability":1}]}`,
		"bad probability":  `{"version":1,"capacity":2,"state_dim":1,"action_dim":1,"transitions":[{"state":[1],"action":[0],"next_state":[1],"probability":0}]}`,
		"trailing data":    valid + ` {}`,
		"null transitions": `{"version":1,"capacity":2,"transitions":null}`,
	}
	for name, in := range cases {
		if name == "null transitions" {
			// A log without transitions is valid when the dimensions are unknown.
			if _, err := Decode(strings.NewReader(in)); err != nil {
				t.Errorf("%s: %v", name, err)
			}
			continue
		}
		if _, err := Decode(strings.NewReader(in)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestEncodeFailsOnBrokenWriter(t *testing.T) {
	if err := filled(t).Encode(failWriter{}); err == nil {
		t.Fatal("Encode into a failing writer returned no error")
	}
}

type failWriter struct{}

func (failWriter) Write([]byte) (int, error) { return 0, os.ErrClosed }
