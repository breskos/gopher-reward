package transition

import (
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestLogStateRestoresStorageOrderAndSampling(t *testing.T) {
	l, err := NewLog(3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 5 { // wraps around: the storage order is not the age order
		if err := l.Append(Transition{State: []float64{float64(i)}, Action: []float64{1}, Reward: float64(i), NextState: []float64{0}, Probability: 1}); err != nil {
			t.Fatal(err)
		}
	}
	s := l.State()
	back, err := RestoreLog(s)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back.Snapshot(), l.Snapshot()) {
		t.Fatal("the restored log holds other transitions")
	}
	a := rand.New(rand.NewPCG(1, 2))
	b := rand.New(rand.NewPCG(1, 2))
	x, _ := l.Sample(a, 10)
	y, _ := back.Sample(b, 10)
	if !reflect.DeepEqual(x, y) {
		t.Fatal("sampling differs after the restore")
	}
	s.Items[0].State[0] = 99
	if l.State().Items[0].State[0] == 99 {
		t.Fatal("State shares memory with the log")
	}
}

func TestRestoreLogRejectsBadStates(t *testing.T) {
	ok := Transition{State: []float64{1}, Action: []float64{0}, NextState: []float64{2}, Probability: 1}
	cases := map[string]LogState{
		"zero capacity":      {Capacity: 0},
		"too many items":     {Capacity: 1, StateDim: 1, ActionDim: 1, Items: []Transition{ok, ok}},
		"position unfilled":  {Capacity: 3, Next: 1, StateDim: 1, ActionDim: 1, Items: []Transition{ok}},
		"negative position":  {Capacity: 1, Next: -1, StateDim: 1, ActionDim: 1, Items: []Transition{ok}},
		"position past data": {Capacity: 2, Next: 2, StateDim: 1, ActionDim: 1, Items: []Transition{ok, ok}},
		"no dims":            {Capacity: 2, Items: []Transition{ok}},
		"bad item":           {Capacity: 2, StateDim: 1, ActionDim: 1, Items: []Transition{{State: []float64{1}, Action: []float64{0}, NextState: []float64{2}, Probability: 0}}},
		"item of other size": {Capacity: 2, StateDim: 2, ActionDim: 1, Items: []Transition{ok}},
	}
	for name, s := range cases {
		if _, err := RestoreLog(s); err == nil {
			t.Errorf("%s: restored without error", name)
		}
	}
}
