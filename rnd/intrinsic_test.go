package rnd

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-reward/env"
	"github.com/breskos/gopher-reward/envs"
)

// WrapIntrinsic leaves the reward as it is and reports the bonus that Wrap
// would add, step for step, for the same bonus configuration.
func TestWrapIntrinsicReportsTheBonusApart(t *testing.T) {
	newBonus := func() *Bonus {
		b, err := New(2, Config{Coef: 0.5, UpdateEvery: 8, Seed: 2})
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	g1, _ := envs.NewSparseGrid(5, 20)
	g2, _ := envs.NewSparseGrid(5, 20)
	added, err := Wrap(g1, newBonus())
	if err != nil {
		t.Fatal(err)
	}
	apart, err := WrapIntrinsic(g2, newBonus())
	if err != nil {
		t.Fatal(err)
	}
	var _ env.IntrinsicReporter = apart
	for episode := range 3 {
		if _, err := added.Reset(rand.New(rand.NewPCG(uint64(episode), 1))); err != nil {
			t.Fatal(err)
		}
		if _, err := apart.Reset(rand.New(rand.NewPCG(uint64(episode), 1))); err != nil {
			t.Fatal(err)
		}
		if apart.LastIntrinsic() != 0 {
			t.Fatalf("LastIntrinsic %v after a reset", apart.LastIntrinsic())
		}
		for i := 0; ; i++ {
			a := []float64{float64(i % 4)}
			s1, err := added.Step(a)
			if err != nil {
				t.Fatal(err)
			}
			s2, err := apart.Step(a)
			if err != nil {
				t.Fatal(err)
			}
			if s2.Reward+apart.LastIntrinsic() != s1.Reward {
				t.Fatalf("episode %d step %d: reward %v plus bonus %v, Wrap gives %v", episode, i, s2.Reward, apart.LastIntrinsic(), s1.Reward)
			}
			if apart.LastIntrinsic() < 0 {
				t.Fatalf("bonus %v is negative", apart.LastIntrinsic())
			}
			if s1.Done() != s2.Done() {
				t.Fatal("the two environments ended at different steps")
			}
			if s1.Done() {
				break
			}
		}
		if !(apart.Intrinsic > 0) {
			t.Errorf("episode %d: no bonus at all", episode)
		}
		if apart.Intrinsic != added.Intrinsic || apart.Extrinsic != added.Extrinsic {
			t.Errorf("returns: apart %v/%v, added %v/%v", apart.Extrinsic, apart.Intrinsic, added.Extrinsic, added.Intrinsic)
		}
	}
	if _, err := apart.Step([]float64{0}); err == nil {
		t.Error("a step after the end of the episode was accepted")
	}
	cart, _ := envs.NewCartPole(nil)
	if _, err := WrapIntrinsic(cart, newBonus()); err == nil {
		t.Error("observations of another size were accepted")
	}
}
