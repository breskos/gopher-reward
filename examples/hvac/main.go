// Command hvac learns how hard to run a room heater over a 48-hour day, with
// an outdoor temperature that follows the day and an energy cost. SAC learns
// from simulated days; its result is compared with the exact optimum from
// dynamic programming on a temperature grid and with simple heater rules.
package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/breskos/gopher-reward/internal/usecase"
)

func main() {
	seed := flag.Uint64("seed", 1, "seed of the run")
	steps := flag.Int("steps", 60000, "training steps of SAC")
	episodes := flag.Int("episodes", 2000, "days of each evaluation")
	flag.Parse()

	h := usecase.DefaultHVAC()
	fmt.Printf("A room over %d hours. The heater (power 0 to 1) warms the room by up to %.0f °C an hour,\n", h.Horizon, h.Gain)
	fmt.Printf("the room leaks towards the outdoor temperature (1 to 11 °C). Comfort is %.0f °C; energy costs %.1f per unit power.\n\n",
		h.Comfort, h.EnergyCost)

	rep, err := usecase.RunHVAC(*seed, *steps, *episodes)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("Undiscounted return of one day (higher is better):\n")
	fmt.Printf("  optimal, dynamic programming           %9.2f  (exact from 18 °C: %.2f)\n", rep.Optimal.Mean, rep.OptimalExact)
	fmt.Printf("  learned (SAC), by simulation           %9.2f  ± %.2f\n", rep.SAC.Mean, 2*rep.SAC.StdErr)
	fmt.Printf("  thermostat (full below %.0f °C)         %9.2f  ± %.2f\n", h.Comfort, rep.Thermostat.Mean, 2*rep.Thermostat.StdErr)
	fmt.Printf("  best constant power %.2f               %9.2f  ± %.2f\n", rep.ConstantU, rep.Constant.Mean, 2*rep.Constant.StdErr)
	fmt.Printf("  heater off                             %9.2f  ± %.2f\n", rep.Off.Mean, 2*rep.Off.StdErr)
	fmt.Printf("  random power                           %9.2f  ± %.2f\n", rep.Random.Mean, 2*rep.Random.StdErr)
}
