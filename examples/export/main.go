// Command export trains a PPO policy on cart-pole, saves its network as an ONNX
// file, reads the file back and checks that the loaded network gives the same
// outputs on random observations. The ONNX file is what another runtime loads.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-reward/envs"
	"github.com/breskos/gopher-reward/export"
	"github.com/breskos/gopher-reward/pg"
)

func main() {
	steps := flag.Int("steps", 20000, "environment steps to train for")
	seed := flag.Uint64("seed", 1, "seed of the run")
	flag.Parse()

	ctx := context.Background()
	e, err := envs.NewCartPole(nil)
	if err != nil {
		log.Fatal(err)
	}
	res, err := pg.Train(ctx, e, pg.Config{Method: pg.PPO, TotalSteps: *steps, Seed: *seed}, nil)
	if err != nil {
		log.Fatal(err)
	}

	dir, err := os.MkdirTemp("", "export")
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	path := filepath.Join(dir, "actor.onnx")
	if err := export.SaveNetwork(path, res.Actor); err != nil {
		log.Fatal(err)
	}
	loaded, err := export.LoadNetwork(path)
	if err != nil {
		log.Fatal(err)
	}

	rng := rand.New(rand.NewPCG(*seed, 5))
	largest := 0.0
	const samples = 1000
	for range samples {
		x := make([]float64, res.Actor.InputSize())
		for i := range x {
			x[i] = rng.Float64()*2 - 1
		}
		want, err := res.Actor.Predict(x)
		if err != nil {
			log.Fatal(err)
		}
		got, err := loaded.Predict(x)
		if err != nil {
			log.Fatal(err)
		}
		for i := range want {
			largest = math.Max(largest, math.Abs(want[i]-got[i]))
		}
	}
	fmt.Printf("PPO actor after %d steps: %d inputs, %d outputs, saved as ONNX and loaded again\n",
		res.Steps, res.Actor.InputSize(), res.Actor.OutputSize())
	// Float32 storage in ONNX rounds the weights, so the outputs agree to about
	// 1e-8 rather than exactly; the check is on the bound, not the value.
	fmt.Printf("loaded outputs agree with the trained network on %d random observations, within 1e-6: %t\n", samples, largest < 1e-6)
}
