package space_test

import (
	"fmt"

	"github.com/breskos/gopher-reward/space"
)

func Example() {
	actions, _ := space.NewDiscrete(3)
	onehot, _ := actions.Encode([]float64{2})
	fmt.Println("one-hot:", onehot)

	obs, _ := space.NewBox([]float64{-1, 0}, []float64{1, 10})
	fmt.Println("contains (0.5, 3):", obs.Contains([]float64{0.5, 3}))
	fmt.Println("contains (2, 3):", obs.Contains([]float64{2, 3}))

	// Output:
	// one-hot: [0 0 1]
	// contains (0.5, 3): true
	// contains (2, 3): false
}
