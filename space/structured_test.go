package space

import (
	"errors"
	"math/rand/v2"
	"reflect"
	"testing"
)

func TestNewMultiDiscreteValidates(t *testing.T) {
	if _, err := NewMultiDiscrete(); err == nil {
		t.Error("no dimensions gave no error")
	}
	if _, err := NewMultiDiscrete(3, 0); err == nil {
		t.Error("a dimension with no choices gave no error")
	}
	m, err := NewMultiDiscrete(3, 2)
	if err != nil {
		t.Fatal(err)
	}
	if m.Dim() != 2 || m.Width() != 5 || !reflect.DeepEqual(m.Sizes(), []int{3, 2}) {
		t.Fatalf("dim %d, width %d, sizes %v", m.Dim(), m.Width(), m.Sizes())
	}
	s := m.Sizes()
	s[0] = 99
	if m.Sizes()[0] != 3 {
		t.Fatal("Sizes returned the internal slice")
	}
}

func TestMultiDiscreteContainsSampleEncode(t *testing.T) {
	m, _ := NewMultiDiscrete(3, 2)
	for _, x := range [][]float64{{0, 0}, {2, 1}} {
		if !m.Contains(x) {
			t.Errorf("%v should be contained", x)
		}
	}
	for _, x := range [][]float64{{3, 0}, {0, 2}, {0.5, 0}, {-1, 0}, {0}, {0, 0, 0}} {
		if m.Contains(x) {
			t.Errorf("%v should not be contained", x)
		}
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 50 {
		if x := m.Sample(rng); !m.Contains(x) {
			t.Fatalf("sample %v is not in the space", x)
		}
	}
	enc, err := m.Encode([]float64{2, 1})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{0, 0, 1, 0, 1}; !reflect.DeepEqual(enc, want) {
		t.Fatalf("encode %v, want %v", enc, want)
	}
	if _, err := m.Encode([]float64{3, 0}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode outside: %v", err)
	}
}

func TestNewMultiBinaryValidates(t *testing.T) {
	if _, err := NewMultiBinary(0); err == nil {
		t.Error("zero flags gave no error")
	}
	b, err := NewMultiBinary(3)
	if err != nil {
		t.Fatal(err)
	}
	if b.Dim() != 3 || b.Width() != 3 {
		t.Fatalf("dim %d width %d", b.Dim(), b.Width())
	}
}

func TestMultiBinaryContainsSampleEncode(t *testing.T) {
	b, _ := NewMultiBinary(3)
	if !b.Contains([]float64{0, 1, 1}) {
		t.Error("a 0/1 vector should be contained")
	}
	for _, x := range [][]float64{{0, 2, 1}, {0, 1}, {0.5, 0, 0}} {
		if b.Contains(x) {
			t.Errorf("%v should not be contained", x)
		}
	}
	rng := rand.New(rand.NewPCG(3, 4))
	for range 20 {
		if x := b.Sample(rng); !b.Contains(x) {
			t.Fatalf("sample %v is not in the space", x)
		}
	}
	enc, err := b.Encode([]float64{1, 0, 1})
	if err != nil || !reflect.DeepEqual(enc, []float64{1, 0, 1}) {
		t.Fatalf("encode %v, %v", enc, err)
	}
	if _, err := b.Encode([]float64{2, 0, 0}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode outside: %v", err)
	}
}

func TestNewDictValidates(t *testing.T) {
	d1, _ := NewDiscrete(2)
	if _, err := NewDict(); err == nil {
		t.Error("no parts gave no error")
	}
	if _, err := NewDict(Named{Name: "", Space: d1}); err == nil {
		t.Error("an empty name gave no error")
	}
	if _, err := NewDict(Named{Name: "a", Space: d1}, Named{Name: "a", Space: d1}); err == nil {
		t.Error("a repeated name gave no error")
	}
	if _, err := NewDict(Named{Name: "a", Space: nil}); err == nil {
		t.Error("a part without space gave no error")
	}
}

func TestDictLayoutAndValues(t *testing.T) {
	d1, _ := NewDiscrete(3)
	box, _ := NewBox([]float64{0, -1}, []float64{1, 1})
	d, err := NewDict(Named{"shelf", d1}, Named{"price", box})
	if err != nil {
		t.Fatal(err)
	}
	if d.Dim() != 3 || d.Width() != 5 {
		t.Fatalf("dim %d width %d, want 3 and 5", d.Dim(), d.Width())
	}
	if !reflect.DeepEqual(d.Names(), []string{"shelf", "price"}) {
		t.Fatalf("names %v", d.Names())
	}
	if p, ok := d.Part("price"); !ok || p.Dim() != 2 {
		t.Fatal("Part did not find price")
	}
	if _, ok := d.Part("missing"); ok {
		t.Fatal("Part found a name that is not there")
	}
	x := []float64{2, 0.5, -0.25}
	if !d.Contains(x) {
		t.Fatalf("%v should be contained", x)
	}
	for _, bad := range [][]float64{{3, 0, 0}, {0, 2, 0}, {0, 0}} {
		if d.Contains(bad) {
			t.Errorf("%v should not be contained", bad)
		}
	}
	enc, err := d.Encode(x)
	if err != nil {
		t.Fatal(err)
	}
	if want := []float64{0, 0, 1, 0.5, -0.25}; !reflect.DeepEqual(enc, want) {
		t.Fatalf("encode %v, want %v", enc, want)
	}
	if _, err := d.Encode([]float64{3, 0, 0}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode outside: %v", err)
	}
	if _, err := d.Encode([]float64{0}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode of the wrong length: %v", err)
	}
	rng := rand.New(rand.NewPCG(5, 6))
	for range 20 {
		if s := d.Sample(rng); !d.Contains(s) {
			t.Fatalf("sample %v is not in the space", s)
		}
	}
}

func TestNewTupleValidatesAndNests(t *testing.T) {
	if _, err := NewTuple(); err == nil {
		t.Error("no parts gave no error")
	}
	if _, err := NewTuple(nil); err == nil {
		t.Error("a nil part gave no error")
	}
	m, _ := NewMultiDiscrete(2, 2)
	b, _ := NewMultiBinary(2)
	tu, err := NewTuple(m, b)
	if err != nil {
		t.Fatal(err)
	}
	if tu.Dim() != 4 || tu.Width() != 6 {
		t.Fatalf("dim %d width %d, want 4 and 6", tu.Dim(), tu.Width())
	}
	x := []float64{1, 0, 1, 1}
	if !tu.Contains(x) {
		t.Fatalf("%v should be contained", x)
	}
	if tu.Contains([]float64{1, 0, 1, 2}) {
		t.Error("a binary part outside 0/1 is contained")
	}
	enc, err := tu.Encode(x)
	if err != nil || !reflect.DeepEqual(enc, []float64{0, 1, 1, 0, 1, 1}) {
		t.Fatalf("encode %v, %v", enc, err)
	}
	if _, err := tu.Encode([]float64{1, 0, 1, 2}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode outside: %v", err)
	}
	if _, err := tu.Encode([]float64{1}); !errors.Is(err, ErrNotInSpace) {
		t.Fatalf("encode of the wrong length: %v", err)
	}
	rng := rand.New(rand.NewPCG(7, 8))
	if s := tu.Sample(rng); !tu.Contains(s) {
		t.Fatalf("sample %v is not in the space", s)
	}
}
