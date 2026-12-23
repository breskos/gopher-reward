package sumtree

import "testing"

// BenchmarkTreeSet updates one priority of a 100,000-leaf tree, as the prioritized
// replay does after each learning step.
func BenchmarkTreeSet(b *testing.B) {
	t, err := New(100000)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		if err := t.Set(i%100000, float64(i%7)+1); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkTreeFind draws one sample by priority from a 100,000-leaf tree.
func BenchmarkTreeFind(b *testing.B) {
	t, err := New(100000)
	if err != nil {
		b.Fatal(err)
	}
	for i := range 100000 {
		if err := t.Set(i, float64(i%7)+1); err != nil {
			b.Fatal(err)
		}
	}
	u := t.Total()
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		t.Find(u * float64(i%1000) / 1000)
	}
}
