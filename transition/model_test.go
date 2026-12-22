package transition

import (
	"bytes"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

// TestLogMatchesReferenceModel drives the ring buffer with random appends and
// compares every snapshot with a plain slice that keeps the last capacity
// transitions.
func TestLogMatchesReferenceModel(t *testing.T) {
	rng := rand.New(rand.NewPCG(31, 41))
	for _, capacity := range []int{1, 2, 3, 7, 16} {
		l, err := NewLog(capacity)
		if err != nil {
			t.Fatal(err)
		}
		var ref []Transition
		for i := range 200 {
			x := Transition{
				State:       []float64{rng.Float64(), rng.Float64()},
				Action:      []float64{float64(rng.IntN(3))},
				Reward:      rng.NormFloat64(),
				NextState:   []float64{rng.Float64(), rng.Float64()},
				Done:        rng.IntN(5) == 0,
				Probability: 0.1 + 0.9*rng.Float64(),
			}
			if err := l.Append(x); err != nil {
				t.Fatal(err)
			}
			ref = append(ref, x)
			if len(ref) > capacity {
				ref = ref[1:]
			}
			if i%17 == 0 || i == 199 {
				if got := l.Snapshot(); !reflect.DeepEqual(got, ref) {
					t.Fatalf("capacity %d, append %d: snapshot differs from the model", capacity, i)
				}
				if l.Len() != len(ref) {
					t.Fatalf("Len = %d, model %d", l.Len(), len(ref))
				}
			}
		}
	}
}

// TestSampleIsRoughlyUniform checks that every stored transition is drawn with
// about the same frequency.
func TestSampleIsRoughlyUniform(t *testing.T) {
	l, _ := NewLog(4)
	for i := range 4 {
		_ = l.Append(Transition{State: []float64{float64(i)}, NextState: []float64{0}, Action: []float64{0}, Probability: 1})
	}
	rng := rand.New(rand.NewPCG(2, 3))
	const draws = 40000
	batch, err := l.Sample(rng, draws)
	if err != nil {
		t.Fatal(err)
	}
	counts := make([]int, 4)
	for _, x := range batch {
		counts[int(x.State[0])]++
	}
	for i, c := range counts {
		if c < draws/4-draws/50 || c > draws/4+draws/50 {
			t.Fatalf("transition %d drawn %d times of %d, expected about %d", i, c, draws, draws/4)
		}
	}
}

func TestSaveOverwritesExistingFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "log.json")
	if err := os.WriteFile(path, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	l, _ := NewLog(2)
	_ = l.Append(tr(1, 1))
	if err := Save(path, l); err != nil {
		t.Fatal(err)
	}
	back, err := Load(path)
	if err != nil || back.Len() != 1 {
		t.Fatalf("Load after overwrite: %v, %d", err, back.Len())
	}
}

func TestEncodeEmptyLogRoundTrip(t *testing.T) {
	l, _ := NewLog(8)
	var buf bytes.Buffer
	if err := l.Encode(&buf); err != nil {
		t.Fatal(err)
	}
	back, err := Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if back.Len() != 0 || back.Capacity() != 8 {
		t.Fatalf("empty round trip: len %d, capacity %d", back.Len(), back.Capacity())
	}
	// A decoded empty log accepts transitions of any width.
	if err := back.Append(tr(1, 1)); err != nil {
		t.Fatalf("append after decoding an empty log: %v", err)
	}
}

func TestDecodeChecksEveryTransitionLength(t *testing.T) {
	in := `{"version":1,"capacity":3,"state_dim":1,"action_dim":1,"transitions":[` +
		`{"state":[1],"action":[0],"next_state":[1],"probability":1},` +
		`{"state":[1,2],"action":[0],"next_state":[1,2],"probability":1}]}`
	if _, err := Decode(bytesReader(in)); err == nil {
		t.Fatal("transition of another width accepted")
	}
}

func TestAppendAfterWrapKeepsOrder(t *testing.T) {
	l, _ := NewLog(3)
	for i := range 7 {
		_ = l.Append(tr(float64(i), float64(i)))
	}
	got := []float64{}
	for _, x := range l.Snapshot() {
		got = append(got, x.Reward)
	}
	if !reflect.DeepEqual(got, []float64{4, 5, 6}) {
		t.Fatalf("order after wrap = %v", got)
	}
}
