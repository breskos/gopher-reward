package envs

import (
	"math/rand/v2"
	"testing"
)

func TestDialsScoresTheTarget(t *testing.T) {
	d, err := NewDials()
	if err != nil {
		t.Fatal(err)
	}
	obs, err := d.Reset(rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatal(err)
	}
	if len(obs) != 2*DialsSettings {
		t.Fatalf("observation has %d values", len(obs))
	}
	// the one-hot target: exactly one 1 in each dial's block
	for k := range 2 {
		ones := 0
		for j := range DialsSettings {
			if obs[k*DialsSettings+j] == 1 {
				ones++
			}
		}
		if ones != 1 {
			t.Fatalf("dial %d block %v is not one-hot", k, obs[k*DialsSettings:(k+1)*DialsSettings])
		}
	}
	target := [2]int{}
	for k := range 2 {
		for j := range DialsSettings {
			if obs[k*DialsSettings+j] == 1 {
				target[k] = j
			}
		}
	}
	st, err := d.Step([]float64{float64(target[0]), float64(target[1])})
	if err != nil || st.Reward != 1 {
		t.Fatalf("both dials on target: reward %v, error %v; want 1", st.Reward, err)
	}
	// the step drew a new target, which the observation shows
	next := [2]int{}
	for k := range 2 {
		for j := range DialsSettings {
			if st.Observation[k*DialsSettings+j] == 1 {
				next[k] = j
			}
		}
	}
	wrong := float64((next[0] + 1) % DialsSettings)
	st, err = d.Step([]float64{wrong, float64(next[1])})
	if err != nil || st.Reward != 0.5 {
		t.Fatalf("one dial off target: reward %v, error %v; want 0.5", st.Reward, err)
	}
}

func TestDialsEpisodeEndsAfterTheHorizon(t *testing.T) {
	d, _ := NewDials()
	if _, err := d.Reset(rand.New(rand.NewPCG(3, 4))); err != nil {
		t.Fatal(err)
	}
	for i := 1; i <= dialsHorizon; i++ {
		st, err := d.Step([]float64{0, 0})
		if err != nil {
			t.Fatal(err)
		}
		if st.Done() != (i == dialsHorizon) {
			t.Fatalf("step %d: done %v", i, st.Done())
		}
	}
}

func TestDialsRefusesBadActions(t *testing.T) {
	d, _ := NewDials()
	if _, err := d.Step([]float64{0, 0}); err == nil {
		t.Error("a step before Reset was accepted")
	}
	if _, err := d.Reset(rand.New(rand.NewPCG(5, 6))); err != nil {
		t.Fatal(err)
	}
	bad := [][]float64{{0}, {0, 0, 0}, {3, 0}, {-1, 0}, {0.5, 0}}
	for _, a := range bad {
		if _, err := d.Step(a); err == nil {
			t.Errorf("action %v accepted", a)
		}
	}
}

// TestDialsDictMatchesFlat checks that the dictionary form gives the same values
// in the same order as the flat form, for the same seed.
func TestDialsDictMatchesFlat(t *testing.T) {
	flat, _ := NewDials()
	dict, _ := NewDialsDict()
	a, err := flat.Reset(rand.New(rand.NewPCG(7, 8)))
	if err != nil {
		t.Fatal(err)
	}
	b, err := dict.Reset(rand.New(rand.NewPCG(7, 8)))
	if err != nil {
		t.Fatal(err)
	}
	if len(a) != len(b) {
		t.Fatalf("sizes %d and %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("value %d: %v and %v", i, a[i], b[i])
		}
	}
	if dict.ObservationSpace().Dim() != flat.ObservationSpace().Dim() {
		t.Errorf("dimensions %d and %d", dict.ObservationSpace().Dim(), flat.ObservationSpace().Dim())
	}
}
