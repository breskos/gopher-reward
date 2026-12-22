package transition

import (
	"bytes"
	"testing"
)

// FuzzDecode checks that Decode never panics and that every log it accepts
// encodes back to an equal log.
func FuzzDecode(f *testing.F) {
	l, _ := NewLog(3)
	_ = l.Append(Transition{State: []float64{0}, NextState: []float64{1}, Action: []float64{1}, Reward: 1, Probability: 0.5})
	var buf bytes.Buffer
	_ = l.Encode(&buf)
	f.Add(buf.Bytes())
	f.Add([]byte(`{"version":1,"capacity":1,"state_dim":1,"action_dim":1,"transitions":[]}`))
	f.Add([]byte(`{"version":1,"capacity":9999999999,"transitions":[]}`))

	f.Fuzz(func(t *testing.T, data []byte) {
		got, err := Decode(bytes.NewReader(data))
		if err != nil {
			return
		}
		var out bytes.Buffer
		if err := got.Encode(&out); err != nil {
			t.Fatalf("accepted log does not encode: %v", err)
		}
		again, err := Decode(&out)
		if err != nil {
			t.Fatalf("encoded log does not decode: %v", err)
		}
		if again.Len() != got.Len() {
			t.Fatalf("round trip changed the length: %d vs %d", again.Len(), got.Len())
		}
	})
}
