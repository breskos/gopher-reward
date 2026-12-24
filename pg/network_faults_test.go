package pg

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/space"
)

func TestPolicyFallbacksOnAWrongObservation(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	actor, err := newActor(4, 3, []int{8}, rng)
	if err != nil {
		t.Fatal(err)
	}
	if got := Greedy(actor)([]float64{1}); len(got) != 1 || got[0] != 0 {
		t.Errorf("greedy on a short observation: %v, want [0]", got)
	}
	box, err := space.NewBox([]float64{-1}, []float64{1})
	if err != nil {
		t.Fatal(err)
	}
	gauss, err := newGaussianActor(4, 1, []int{8}, rng)
	if err != nil {
		t.Fatal(err)
	}
	if got := Mean(gauss, box)([]float64{1}); len(got) != 1 || got[0] != 0 {
		t.Errorf("mean on a short observation: %v, want zeros", got)
	}
}
