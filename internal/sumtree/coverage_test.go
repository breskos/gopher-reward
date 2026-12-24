package sumtree

import "testing"

func TestLenAndFindBeyondTheTotal(t *testing.T) {
	tr, err := New(4)
	if err != nil {
		t.Fatal(err)
	}
	if tr.Len() != 4 {
		t.Fatalf("Len %d, want 4", tr.Len())
	}
	for i := range 4 {
		if err := tr.Set(i, 1); err != nil {
			t.Fatal(err)
		}
	}
	// A draw past the total lands on the last leaf rather than beyond the tree.
	if got := tr.Find(1e9); got != 3 {
		t.Fatalf("Find past the total = %d, want the last leaf 3", got)
	}
}
