package transition_test

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/transition"
)

func benchLog(b *testing.B, capacity int) *transition.Log {
	l, err := transition.NewLog(capacity)
	if err != nil {
		b.Fatal(err)
	}
	t := transition.Transition{State: []float64{1, 2, 3, 4}, Action: []float64{0}, Reward: 1, NextState: []float64{2, 3, 4, 5}, Probability: 1}
	for range capacity {
		if err := l.Append(t); err != nil {
			b.Fatal(err)
		}
	}
	return l
}

func BenchmarkLogAppend(b *testing.B) {
	l, err := transition.NewLog(100000)
	if err != nil {
		b.Fatal(err)
	}
	t := transition.Transition{State: []float64{1, 2, 3, 4}, Action: []float64{0}, Reward: 1, NextState: []float64{2, 3, 4, 5}, Probability: 1}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := l.Append(t); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkLogAppendFull appends to a full log, which reuses the storage of the
// transitions it drops.
func BenchmarkLogAppendFull(b *testing.B) {
	l, err := transition.NewLog(1000)
	if err != nil {
		b.Fatal(err)
	}
	t := transition.Transition{State: []float64{1, 2, 3, 4}, Action: []float64{0}, Reward: 1, NextState: []float64{2, 3, 4, 5}, Probability: 1}
	for range 1000 {
		if err := l.Append(t); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := l.Append(t); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkLogSample draws a batch of 128 from a full log of 100,000 transitions,
// the size of the replay buffer of the defaults.
func BenchmarkLogSample(b *testing.B) {
	l := benchLog(b, 100000)
	rng := rand.New(rand.NewPCG(1, 2))
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := l.Sample(rng, 128); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkLogSampleInto is BenchmarkLogSample with a batch that is reused, as a
// training loop does.
func BenchmarkLogSampleInto(b *testing.B) {
	l := benchLog(b, 100000)
	rng := rand.New(rand.NewPCG(1, 2))
	var batch []transition.Transition
	var err error
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if batch, err = l.SampleInto(rng, batch, 128); err != nil {
			b.Fatal(err)
		}
	}
}
