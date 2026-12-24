package infer

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

func testNet(t *testing.T, seed uint64, inputs, outputs int) *nn.Network {
	t.Helper()
	net, err := nn.New(nn.Config{
		Inputs: inputs, Hidden: []int{5}, Outputs: outputs,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear,
		Rand: rand.New(rand.NewPCG(seed, 1)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return net
}

// The cache gives the same values as the network's Predict, for several networks.
func TestCacheMatchesPredict(t *testing.T) {
	c := NewCache()
	a := testNet(t, 1, 3, 2)
	b := testNet(t, 2, 3, 4)
	x := []float64{0.5, -1, 2}
	for _, net := range []*nn.Network{a, b, a} {
		want, err := net.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		got, err := c.Predict(net, x)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("%d outputs, want %d", len(got), len(want))
		}
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("output %d = %v, want %v", i, got[i], want[i])
			}
		}
	}
}

// After the first call a prediction allocates nothing.
func TestCacheAllocatesNothingAfterWarmUp(t *testing.T) {
	c := NewCache()
	net := testNet(t, 3, 3, 2)
	x := []float64{1, 2, 3}
	if _, err := c.Predict(net, x); err != nil {
		t.Fatal(err)
	}
	allocs := testing.AllocsPerRun(100, func() {
		if _, err := c.Predict(net, x); err != nil {
			t.Fatal(err)
		}
	})
	if allocs != 0 {
		t.Fatalf("a cached prediction allocated %v times, want 0", allocs)
	}
}

// A wrong input size is an error, as with Predict.
func TestCacheRejectsWrongInput(t *testing.T) {
	c := NewCache()
	net := testNet(t, 4, 3, 2)
	if _, err := c.Predict(net, []float64{1}); err == nil {
		t.Fatal("a wrong input size was accepted")
	}
}
