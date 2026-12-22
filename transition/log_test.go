package transition

import (
	"math"
	"math/rand/v2"
	"sync"
	"testing"
)

func tr(state, reward float64) Transition {
	return Transition{
		State:       []float64{state},
		Action:      []float64{1},
		Reward:      reward,
		NextState:   []float64{state + 1},
		Done:        false,
		Probability: 0.5,
	}
}

func TestNewLogValidation(t *testing.T) {
	if _, err := NewLog(0); err == nil {
		t.Fatal("capacity 0 accepted")
	}
	l, err := NewLog(3)
	if err != nil {
		t.Fatal(err)
	}
	if l.Capacity() != 3 || l.Len() != 0 {
		t.Fatalf("Capacity, Len = %d, %d", l.Capacity(), l.Len())
	}
}

func TestAppendKeepsMostRecent(t *testing.T) {
	l, _ := NewLog(3)
	for i := range 5 {
		if err := l.Append(tr(float64(i), float64(i))); err != nil {
			t.Fatal(err)
		}
	}
	if l.Len() != 3 {
		t.Fatalf("Len = %d, want 3", l.Len())
	}
	snap := l.Snapshot()
	for i, want := range []float64{2, 3, 4} {
		if snap[i].Reward != want {
			t.Fatalf("snapshot[%d].Reward = %v, want %v (oldest first)", i, snap[i].Reward, want)
		}
	}
}

func TestAppendCopiesTheTransition(t *testing.T) {
	l, _ := NewLog(2)
	x := tr(1, 1)
	if err := l.Append(x); err != nil {
		t.Fatal(err)
	}
	x.State[0] = 99
	if got := l.Snapshot()[0].State[0]; got != 1 {
		t.Fatalf("log shares memory with the caller: state %v", got)
	}
	snap := l.Snapshot()
	snap[0].Reward = 42
	if l.Snapshot()[0].Reward == 42 {
		t.Fatal("Snapshot returned the internal slice")
	}
}

func TestAppendRejectsInvalid(t *testing.T) {
	l, _ := NewLog(10)
	bad := map[string]Transition{
		"empty state":      {State: nil, NextState: nil, Action: []float64{0}, Probability: 1},
		"next dim":         {State: []float64{1}, NextState: []float64{1, 2}, Action: []float64{0}, Probability: 1},
		"empty action":     {State: []float64{1}, NextState: []float64{1}, Probability: 1},
		"nan state":        {State: []float64{math.NaN()}, NextState: []float64{1}, Action: []float64{0}, Probability: 1},
		"inf next":         {State: []float64{1}, NextState: []float64{math.Inf(1)}, Action: []float64{0}, Probability: 1},
		"inf action":       {State: []float64{1}, NextState: []float64{1}, Action: []float64{math.Inf(-1)}, Probability: 1},
		"nan reward":       {State: []float64{1}, NextState: []float64{1}, Action: []float64{0}, Reward: math.NaN(), Probability: 1},
		"zero probability": {State: []float64{1}, NextState: []float64{1}, Action: []float64{0}, Probability: 0},
		"probability > 1":  {State: []float64{1}, NextState: []float64{1}, Action: []float64{0}, Probability: 1.1},
	}
	for name, x := range bad {
		if err := l.Append(x); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if l.Len() != 0 {
		t.Fatalf("rejected transitions were stored: %d", l.Len())
	}
}

func TestAppendRejectsDifferentLengths(t *testing.T) {
	l, _ := NewLog(10)
	if err := l.Append(tr(1, 1)); err != nil {
		t.Fatal(err)
	}
	wide := Transition{
		State: []float64{1, 2}, NextState: []float64{1, 2},
		Action: []float64{0}, Probability: 1,
	}
	if err := l.Append(wide); err == nil {
		t.Fatal("state of a different length accepted")
	}
	twoActions := tr(2, 2)
	twoActions.Action = []float64{0, 1}
	if err := l.Append(twoActions); err == nil {
		t.Fatal("action of a different length accepted")
	}
	if l.Len() != 1 {
		t.Fatalf("Len = %d, want 1", l.Len())
	}
}

func TestSample(t *testing.T) {
	l, _ := NewLog(10)
	if _, err := l.Sample(rand.New(rand.NewPCG(1, 1)), 1); err == nil {
		t.Fatal("Sample on an empty log accepted")
	}
	for i := range 4 {
		_ = l.Append(tr(float64(i), float64(i)))
	}
	rng := rand.New(rand.NewPCG(1, 1))
	if _, err := l.Sample(rng, 0); err == nil {
		t.Fatal("n = 0 accepted")
	}
	if _, err := l.Sample(nil, 1); err == nil {
		t.Fatal("nil random source accepted")
	}
	batch, err := l.Sample(rng, 100)
	if err != nil || len(batch) != 100 {
		t.Fatalf("Sample = %d transitions, %v", len(batch), err)
	}
	seen := map[float64]bool{}
	for _, x := range batch {
		seen[x.Reward] = true
		x.State[0] = -1 // samples are copies
	}
	if len(seen) != 4 {
		t.Fatalf("sampling reached %d of 4 transitions", len(seen))
	}
	if l.Snapshot()[0].State[0] == -1 {
		t.Fatal("Sample returned shared slices")
	}
}

func TestLogIsSafeForConcurrentUse(t *testing.T) {
	l, _ := NewLog(64)
	var wg sync.WaitGroup
	for w := range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range 200 {
				_ = l.Append(tr(float64(w), float64(i)))
			}
		}()
	}
	for r := range 2 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			rng := rand.New(rand.NewPCG(uint64(r), 1))
			for range 200 {
				if batch, err := l.Sample(rng, 8); err == nil {
					_ = batch
				}
				_ = l.Snapshot()
				_ = l.Len()
			}
		}()
	}
	wg.Wait()
	if l.Len() != 64 {
		t.Fatalf("Len = %d after 1600 appends, want 64", l.Len())
	}
}
